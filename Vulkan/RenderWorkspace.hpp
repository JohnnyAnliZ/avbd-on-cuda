#pragma once

#include <cuda_runtime_api.h>
#include "RTG.hpp"
#include "Helpers.hpp"
#include "Transform.hpp"

struct Workspace {
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;

    Helpers::AllocatedBuffer lines_vertices_src;
    Helpers::AllocatedBuffer lines_vertices;

    Helpers::AllocatedBuffer Camera_src;
    Helpers::AllocatedBuffer Camera;
    VkDescriptorSet Camera_descriptors = VK_NULL_HANDLE;

    Helpers::AllocatedBuffer Eye_src;
    Helpers::AllocatedBuffer Eye;
    VkDescriptorSet Eye_descriptors = VK_NULL_HANDLE;

    Helpers::AllocatedBuffer Lights_src;
    Helpers::AllocatedBuffer Lights;
    VkDescriptorSet Lights_descriptors = VK_NULL_HANDLE;

    //transforms for CPU key-frame animated objects
    Helpers::AllocatedBuffer Transforms_src;
    Helpers::AllocatedBuffer Transforms;
    VkDescriptorSet Transforms_descriptors = VK_NULL_HANDLE;

    //transforms for GPU physically animated objects
    Helpers::AllocatedBuffer Physics_Transforms;
    VkDescriptorSet Physics_Transforms_descriptors = VK_NULL_HANDLE;

    //resources for the rendering pipeline
    cudaExternalMemory_t Physics_Transforms_cuda_memory = nullptr;
    Transform* Physics_Transforms_cuda_ptr = nullptr;

    VkSemaphore Physics_ready = VK_NULL_HANDLE;
    cudaExternalSemaphore_t Physics_ready_cuda = nullptr;

    Helpers::AllocatedImage Shadow_Atlas;
    VkImageView Shadow_Atlas_view = VK_NULL_HANDLE;
    VkFramebuffer Shadow_Atlas_FB = VK_NULL_HANDLE;
    VkDescriptorSet Shadow_Atlas_descriptors = VK_NULL_HANDLE;

    Helpers::AllocatedBuffer debug_buffer;
};