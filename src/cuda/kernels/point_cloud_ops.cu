/**
 * CUDA kernels for accelerated point cloud operations.
 *
 * Provides GPU-parallel implementations of:
 * - Depth-to-point-cloud backprojection
 * - Point cloud voxel downsampling
 * - Nearest neighbor search for ICP correspondences
 * - Rigid body transformation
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

#define BLOCK_SIZE 256
#define MAX_POINTS 1048576

extern "C" {

/**
 * Backproject depth image to 3D point cloud.
 * Each thread processes one pixel.
 */
__global__ void depth_to_pointcloud_kernel(
    const float* __restrict__ depth,
    const uint8_t* __restrict__ mask,
    float* __restrict__ points,
    int* __restrict__ point_count,
    const float fx, const float fy,
    const float cx, const float cy,
    const float depth_scale,
    const float min_depth,
    const float max_depth,
    const int width, const int height
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int v = idx / width;
    int u = idx % width;

    float z = depth[idx] / depth_scale;
    bool valid = (z > min_depth) && (z < max_depth);

    if (mask != nullptr) {
        valid = valid && (mask[idx] > 0);
    }

    if (valid) {
        int out_idx = atomicAdd(point_count, 1);
        if (out_idx < MAX_POINTS) {
            points[out_idx * 3 + 0] = (u - cx) * z / fx;
            points[out_idx * 3 + 1] = (v - cy) * z / fy;
            points[out_idx * 3 + 2] = z;
        }
    }
}

/**
 * Apply rigid transformation (R, t) to point cloud.
 * Each thread transforms one point: p' = R * p + t
 */
__global__ void transform_points_kernel(
    const float* __restrict__ points_in,
    float* __restrict__ points_out,
    const float* __restrict__ rotation,  // 3x3 row-major
    const float* __restrict__ translation,  // 3x1
    const int num_points
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float px = points_in[idx * 3 + 0];
    float py = points_in[idx * 3 + 1];
    float pz = points_in[idx * 3 + 2];

    points_out[idx * 3 + 0] = rotation[0] * px + rotation[1] * py + rotation[2] * pz + translation[0];
    points_out[idx * 3 + 1] = rotation[3] * px + rotation[4] * py + rotation[5] * pz + translation[1];
    points_out[idx * 3 + 2] = rotation[6] * px + rotation[7] * py + rotation[8] * pz + translation[2];
}

/**
 * Brute-force nearest neighbor search for ICP correspondences.
 * Each thread finds the nearest target point for one source point.
 */
__global__ void nearest_neighbor_kernel(
    const float* __restrict__ source,
    const float* __restrict__ target,
    int* __restrict__ indices,
    float* __restrict__ distances,
    const int num_source,
    const int num_target,
    const float max_dist_sq
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_source) return;

    float sx = source[idx * 3 + 0];
    float sy = source[idx * 3 + 1];
    float sz = source[idx * 3 + 2];

    float best_dist = max_dist_sq;
    int best_idx = -1;

    for (int j = 0; j < num_target; j++) {
        float dx = sx - target[j * 3 + 0];
        float dy = sy - target[j * 3 + 1];
        float dz = sz - target[j * 3 + 2];
        float dist = dx * dx + dy * dy + dz * dz;

        if (dist < best_dist) {
            best_dist = dist;
            best_idx = j;
        }
    }

    indices[idx] = best_idx;
    distances[idx] = best_dist;
}

/**
 * Compute point-to-point residuals for ICP.
 * Outputs (target[corr[i]] - source[i]) for valid correspondences.
 */
__global__ void compute_residuals_kernel(
    const float* __restrict__ source,
    const float* __restrict__ target,
    const int* __restrict__ correspondences,
    float* __restrict__ residuals,
    int* __restrict__ valid_count,
    const int num_points
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    int corr_idx = correspondences[idx];
    if (corr_idx < 0) return;

    int out_idx = atomicAdd(valid_count, 1);
    residuals[out_idx * 3 + 0] = target[corr_idx * 3 + 0] - source[idx * 3 + 0];
    residuals[out_idx * 3 + 1] = target[corr_idx * 3 + 1] - source[idx * 3 + 1];
    residuals[out_idx * 3 + 2] = target[corr_idx * 3 + 2] - source[idx * 3 + 2];
}

/**
 * Voxel grid downsampling using hash-based binning.
 * Each thread assigns one point to a voxel bin.
 */
__global__ void voxel_hash_kernel(
    const float* __restrict__ points,
    int* __restrict__ voxel_keys,
    const float voxel_size,
    const float origin_x, const float origin_y, const float origin_z,
    const int num_points,
    const int grid_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    int vx = (int)floorf((points[idx * 3 + 0] - origin_x) / voxel_size);
    int vy = (int)floorf((points[idx * 3 + 1] - origin_y) / voxel_size);
    int vz = (int)floorf((points[idx * 3 + 2] - origin_z) / voxel_size);

    vx = max(0, min(vx, grid_dim - 1));
    vy = max(0, min(vy, grid_dim - 1));
    vz = max(0, min(vz, grid_dim - 1));

    voxel_keys[idx] = vx * grid_dim * grid_dim + vy * grid_dim + vz;
}

/**
 * Compute normals from organized point cloud via cross product of neighbors.
 */
__global__ void estimate_normals_kernel(
    const float* __restrict__ points,
    float* __restrict__ normals,
    const int width, const int height
) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    int v = blockIdx.y * blockDim.y + threadIdx.y;

    if (u <= 0 || u >= width - 1 || v <= 0 || v >= height - 1) return;

    int idx = v * width + u;
    int right = v * width + (u + 1);
    int down = (v + 1) * width + u;

    float dx[3], dy[3];
    for (int c = 0; c < 3; c++) {
        dx[c] = points[right * 3 + c] - points[idx * 3 + c];
        dy[c] = points[down * 3 + c] - points[idx * 3 + c];
    }

    float nx = dy[1] * dx[2] - dy[2] * dx[1];
    float ny = dy[2] * dx[0] - dy[0] * dx[2];
    float nz = dy[0] * dx[1] - dy[1] * dx[0];

    float len = sqrtf(nx * nx + ny * ny + nz * nz);
    if (len > 1e-8f) {
        normals[idx * 3 + 0] = nx / len;
        normals[idx * 3 + 1] = ny / len;
        normals[idx * 3 + 2] = nz / len;
    }
}

}  // extern "C"
