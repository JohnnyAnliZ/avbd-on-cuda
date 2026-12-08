#include "PhysicsSystem.hpp"
#include "CudaHelpers.hpp"


void PhysicsSystem::initialize(const RigidBody *bodies, const mat4 *BODY_FROM_LOCALS, const mat4 *BODY_FROM_LOCAL_NORMALS, size_t count){
    if (deviceBodies != nullptr) throw std::runtime_error("Physics already initialized");
    if(count == 0) return;

    {
        RigidBody *allocation = nullptr;
        const size_t bytes = count * sizeof(RigidBody);
        checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&allocation), bytes));

        cudaError_t result = cudaMemcpy(
            allocation, bodies, bytes, cudaMemcpyHostToDevice
        );

        if (result != cudaSuccess) {
            cudaFree(allocation);
            checkCudaErrors(result);
        }

        deviceBodies = allocation;
    }

    {
        mat4 *allocation = nullptr;
        const size_t bytes = count * sizeof(mat4);
        checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&allocation), bytes));

        cudaError_t result = cudaMemcpy(
            allocation, BODY_FROM_LOCALS, bytes, cudaMemcpyHostToDevice
        );

        if (result != cudaSuccess) {
            cudaFree(allocation);
            checkCudaErrors(result);
        }

        device_BODY_FROM_LOCALS = allocation;
    }

        {
        mat4 *allocation = nullptr;
        const size_t bytes = count * sizeof(mat4);
        checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&allocation), bytes));

        cudaError_t result = cudaMemcpy(
            allocation, BODY_FROM_LOCAL_NORMALS, bytes, cudaMemcpyHostToDevice
        );

        if (result != cudaSuccess) {
            cudaFree(allocation);
            checkCudaErrors(result);
        }

        device_BODY_FROM_LOCAL_NORMALS = allocation;
    }
    
    bodyCount = count;

}

PhysicsSystem::~PhysicsSystem(){
    if(deviceBodies != nullptr) cudaFree(deviceBodies);
    if (device_BODY_FROM_LOCALS) cudaFree(device_BODY_FROM_LOCALS);
    if (device_BODY_FROM_LOCAL_NORMALS) cudaFree(device_BODY_FROM_LOCAL_NORMALS);
}