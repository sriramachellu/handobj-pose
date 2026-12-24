/**
 * CUDA kernels for depth image preprocessing.
 *
 * Provides GPU-accelerated:
 * - Bilateral filtering for depth denoising
 * - Depth hole filling via nearest-valid propagation
 * - Depth edge detection for occlusion boundary handling
 * - Depth-to-normal map conversion
 */

// CuPy compiles this file with NVRTC, which provides the CUDA and math built-ins
// but not the C standard headers.
#ifdef __CUDACC_RTC__
typedef unsigned char uint8_t;
#else
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#endif

#define BLOCK_SIZE 16

extern "C" {

/**
 * Bilateral filter for depth images.
 * Preserves edges while smoothing noise, critical for accurate ICP.
 */
__global__ void bilateral_filter_depth_kernel(
    const float* __restrict__ depth_in,
    float* __restrict__ depth_out,
    const int width, const int height,
    const int kernel_radius,
    const float sigma_spatial,
    const float sigma_depth
) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    int v = blockIdx.y * blockDim.y + threadIdx.y;

    if (u >= width || v >= height) return;

    int center_idx = v * width + u;
    float center_depth = depth_in[center_idx];

    if (center_depth <= 0.0f) {
        depth_out[center_idx] = 0.0f;
        return;
    }

    float weight_sum = 0.0f;
    float value_sum = 0.0f;
    float inv_2_sigma_s2 = 1.0f / (2.0f * sigma_spatial * sigma_spatial);
    float inv_2_sigma_d2 = 1.0f / (2.0f * sigma_depth * sigma_depth);

    for (int dv = -kernel_radius; dv <= kernel_radius; dv++) {
        for (int du = -kernel_radius; du <= kernel_radius; du++) {
            int nu = u + du;
            int nv = v + dv;

            if (nu < 0 || nu >= width || nv < 0 || nv >= height) continue;

            float neighbor_depth = depth_in[nv * width + nu];
            if (neighbor_depth <= 0.0f) continue;

            float spatial_dist = (float)(du * du + dv * dv);
            float depth_dist = (center_depth - neighbor_depth) * (center_depth - neighbor_depth);

            float weight = expf(-spatial_dist * inv_2_sigma_s2 - depth_dist * inv_2_sigma_d2);
            weight_sum += weight;
            value_sum += weight * neighbor_depth;
        }
    }

    depth_out[center_idx] = (weight_sum > 1e-8f) ? (value_sum / weight_sum) : center_depth;
}

/**
 * Fill depth holes by propagating nearest valid depth values.
 * Uses a spiral search pattern from each invalid pixel.
 */
__global__ void depth_hole_fill_kernel(
    const float* __restrict__ depth_in,
    float* __restrict__ depth_out,
    const int width, const int height,
    const int max_search_radius
) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    int v = blockIdx.y * blockDim.y + threadIdx.y;

    if (u >= width || v >= height) return;

    int idx = v * width + u;
    float d = depth_in[idx];

    if (d > 0.0f) {
        depth_out[idx] = d;
        return;
    }

    float best_depth = 0.0f;
    float best_dist = (float)(max_search_radius * max_search_radius + 1);

    for (int r = 1; r <= max_search_radius; r++) {
        bool found = false;
        for (int dy = -r; dy <= r; dy++) {
            for (int dx = -r; dx <= r; dx++) {
                if (abs(dx) != r && abs(dy) != r) continue;  // only border of square

                int nu = u + dx;
                int nv = v + dy;
                if (nu < 0 || nu >= width || nv < 0 || nv >= height) continue;

                float nd = depth_in[nv * width + nu];
                if (nd <= 0.0f) continue;

                float dist = (float)(dx * dx + dy * dy);
                if (dist < best_dist) {
                    best_dist = dist;
                    best_depth = nd;
                    found = true;
                }
            }
        }
        if (found) break;
    }

    depth_out[idx] = best_depth;
}

/**
 * Detect depth discontinuities (occlusion boundaries).
 * Outputs a binary edge map where 1 indicates a depth edge.
 */
__global__ void depth_edge_detection_kernel(
    const float* __restrict__ depth,
    uint8_t* __restrict__ edges,
    const int width, const int height,
    const float edge_threshold
) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    int v = blockIdx.y * blockDim.y + threadIdx.y;

    if (u <= 0 || u >= width - 1 || v <= 0 || v >= height - 1) return;

    int idx = v * width + u;
    float center = depth[idx];

    if (center <= 0.0f) {
        edges[idx] = 0;
        return;
    }

    float dx = fabsf(depth[v * width + (u + 1)] - depth[v * width + (u - 1)]) * 0.5f;
    float dy = fabsf(depth[(v + 1) * width + u] - depth[(v - 1) * width + u]) * 0.5f;
    float gradient = sqrtf(dx * dx + dy * dy);

    edges[idx] = (gradient > edge_threshold * center) ? 1 : 0;
}

/**
 * Convert depth image to surface normal map.
 * Uses finite differences on the backprojected point cloud.
 */
__global__ void depth_to_normals_kernel(
    const float* __restrict__ depth,
    float* __restrict__ normals,
    const int width, const int height,
    const float fx, const float fy,
    const float cx, const float cy,
    const float depth_scale
) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    int v = blockIdx.y * blockDim.y + threadIdx.y;

    if (u <= 0 || u >= width - 1 || v <= 0 || v >= height - 1) return;

    int idx = v * width + u;
    float z_c = depth[idx] / depth_scale;
    float z_r = depth[v * width + (u + 1)] / depth_scale;
    float z_d = depth[(v + 1) * width + u] / depth_scale;

    if (z_c <= 0.0f || z_r <= 0.0f || z_d <= 0.0f) {
        normals[idx * 3 + 0] = 0.0f;
        normals[idx * 3 + 1] = 0.0f;
        normals[idx * 3 + 2] = 0.0f;
        return;
    }

    // Backproject neighbors
    float x_c = (u - cx) * z_c / fx;
    float y_c = (v - cy) * z_c / fy;

    float x_r = (u + 1 - cx) * z_r / fx;
    float y_r = (v - cy) * z_r / fy;

    float x_d = (u - cx) * z_d / fx;
    float y_d = (v + 1 - cy) * z_d / fy;

    // Cross product of tangent vectors
    float t1x = x_r - x_c, t1y = y_r - y_c, t1z = z_r - z_c;
    float t2x = x_d - x_c, t2y = y_d - y_c, t2z = z_d - z_c;

    float nx = t1y * t2z - t1z * t2y;
    float ny = t1z * t2x - t1x * t2z;
    float nz = t1x * t2y - t1y * t2x;

    float len = sqrtf(nx * nx + ny * ny + nz * nz);
    if (len > 1e-8f) {
        // Orient toward camera
        if (nz > 0) { nx = -nx; ny = -ny; nz = -nz; }
        normals[idx * 3 + 0] = nx / len;
        normals[idx * 3 + 1] = ny / len;
        normals[idx * 3 + 2] = nz / len;
    }
}

}  // extern "C"
