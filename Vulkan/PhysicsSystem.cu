#include "PhysicsSystem.hpp"
#include "CudaHelpers.hpp"

#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cmath>
#include <stdexcept>

uint32_t cp_list_size_heuristic(uint32_t bodies){
    if(bodies < 65){
        return bodies * (bodies - 1) / 2;
    }
    else{
        return 32 * bodies;
    }
}

void PhysicsSystem::initialize(
    const RigidBody* bodies,
    const mat4* BODY_FROM_LOCALS,
    const mat4* BODY_FROM_LOCAL_NORMALS,
    size_t count,
    bool dynamic,
    const AABB* mortonBounds,
    float friction
) {
    if (deviceBodies != nullptr) {
        throw std::runtime_error("Physics already initialized");
    }
    if (count == 0) return;
    if (!dynamic && mortonBounds == nullptr) {
        throw std::invalid_argument("Fixed Morton bounds are required");
    }
    if (!std::isfinite(friction) || friction < 0.0f) {
        throw std::invalid_argument("Friction must be finite and nonnegative");
    }
    frictionCoefficient = friction;

    // A lone static collider can be queried by every other body without
    // doing its own traversal. Keep the ordinary ordering for multiple statics.
    if (count > 1) {
        for (size_t i = 0; i < count; ++i) {
            if (bodies[i].inverseMass != 0.0f) continue;
            if (lastMortonBody != UINT32_MAX) {
                lastMortonBody = UINT32_MAX;
                break;
            }
            lastMortonBody = static_cast<uint32_t>(i);
        }
    }
    maxCollisionCount = cp_list_size_heuristic(count);

    // Body state and render data.
    checkCudaErrors(cudaMalloc(&deviceBodies, count * sizeof(*deviceBodies)));
    checkCudaErrors(cudaMalloc(&deviceStepBodies, count * sizeof(*deviceStepBodies)));
    checkCudaErrors(cudaMalloc(&device_BODY_FROM_LOCALS, count * sizeof(*device_BODY_FROM_LOCALS)));
    checkCudaErrors(cudaMalloc(&device_BODY_FROM_LOCAL_NORMALS, count * sizeof(*device_BODY_FROM_LOCAL_NORMALS)));

    // LBVH construction.
    checkCudaErrors(cudaMalloc(&deviceAABBs, count * sizeof(*deviceAABBs)));
    checkCudaErrors(cudaMalloc(&deviceMortonBounds, sizeof(*deviceMortonBounds)));
    if (dynamic) {
        const size_t blockCount = (count - 1) / MORTON_BLOCK_SIZE + 1;
        checkCudaErrors(cudaMalloc(&devicePartialMortonBounds,
            blockCount * sizeof(*devicePartialMortonBounds)));
    }
    checkCudaErrors(cudaMalloc(&deviceMortonKeys, count * sizeof(*deviceMortonKeys)));
    checkCudaErrors(cudaMalloc(&deviceSortedMortonKeys, count * sizeof(*deviceSortedMortonKeys)));
    checkCudaErrors(cudaMalloc(&nodes, (2 * count - 1) * sizeof(*nodes)));

    const int n = static_cast<int>(count);
    checkCudaErrors(cub::DeviceRadixSort::SortKeys(nullptr, sortTempBytes, deviceMortonKeys, deviceSortedMortonKeys, n));
    if (sortTempBytes == 0) sortTempBytes = 1;
    checkCudaErrors(cudaMalloc(&deviceSortTemp, sortTempBytes));

    if (count > 1) {
        checkCudaErrors(cudaMalloc(&arrivals, (count - 1) * sizeof(*arrivals)));
        checkCudaErrors(cudaMalloc(&deviceCollisionCount_ptr, sizeof(*deviceCollisionCount_ptr)));
    }

    // Collision pairs, narrow phase, and contact graph.
    checkCudaErrors(cudaMalloc(&deviceContactOffsets, (count + 1) * sizeof(*deviceContactOffsets)));
    checkCudaErrors(cudaMalloc(&deviceColorBodies, count * sizeof(*deviceColorBodies)));

    if (maxCollisionCount > 0) {
        checkCudaErrors(cudaMalloc(&cp_list, maxCollisionCount * sizeof(*cp_list)));
        checkCudaErrors(cudaMalloc(&deviceSATResults, maxCollisionCount * sizeof(*deviceSATResults)));
        checkCudaErrors(cudaMalloc(&deviceManifolds, maxCollisionCount * sizeof(*deviceManifolds)));
        checkCudaErrors(cudaMalloc(&deviceContactMasks, maxCollisionCount * sizeof(*deviceContactMasks)));
        checkCudaErrors(cudaMalloc(&deviceIncidentPairs, 2 * maxCollisionCount * sizeof(*deviceIncidentPairs)));
    }

    // Upload the initial states and fixed mesh transforms.
    dynamicMortonBounds = dynamic;
    checkCudaErrors(cudaMemcpy(deviceBodies, bodies, count * sizeof(*deviceBodies), cudaMemcpyHostToDevice));
    if(!dynamicMortonBounds)
        checkCudaErrors(cudaMemcpy(deviceMortonBounds, mortonBounds, sizeof(*deviceMortonBounds), cudaMemcpyHostToDevice));//just the one
    checkCudaErrors(cudaMemcpy(device_BODY_FROM_LOCALS, BODY_FROM_LOCALS, count * sizeof(*device_BODY_FROM_LOCALS), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(device_BODY_FROM_LOCAL_NORMALS, BODY_FROM_LOCAL_NORMALS, count * sizeof(*device_BODY_FROM_LOCAL_NORMALS), cudaMemcpyHostToDevice));


    bodyCount = count;
}

PhysicsSystem::~PhysicsSystem() {
    if (profileEnd) cudaEventDestroy(profileEnd);
    if (profileStart) cudaEventDestroy(profileStart);
    cudaFree(deviceFrictionImpulses);
    cudaFree(deviceFrictionPairs);
    cudaFree(deviceIncidentPairs);
    cudaFree(deviceContactMasks);
    cudaFree(deviceManifolds);
    cudaFree(deviceSATResults);
    cudaFree(cp_list);
    cudaFree(deviceColorBodies);
    cudaFree(deviceContactOffsets);
    cudaFree(deviceCollisionCount_ptr);
    cudaFree(arrivals);
    cudaFree(deviceSortTemp);
    cudaFree(nodes);
    cudaFree(deviceSortedMortonKeys);
    cudaFree(deviceMortonKeys);
    cudaFree(devicePartialMortonBounds);
    cudaFree(deviceMortonBounds);
    cudaFree(deviceAABBs);
    cudaFree(device_BODY_FROM_LOCAL_NORMALS);
    cudaFree(device_BODY_FROM_LOCALS);
    cudaFree(deviceStepBodies);
    cudaFree(deviceBodies);
}

void PhysicsSystem::read_bodies(std::vector<RigidBody>& bodies) const {
    bodies.resize(bodyCount);
    if (bodyCount != 0) {
        checkCudaErrors(cudaMemcpy(bodies.data(), deviceBodies,
            bodyCount * sizeof(RigidBody), cudaMemcpyDeviceToHost));
    }
}
