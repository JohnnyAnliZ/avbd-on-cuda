#include "AVBD.hpp"
#include "CudaHelpers.hpp"
#include "WinMemHandleHelper.hpp"
#include <stdexcept>
#include "VK.hpp"


void AVBD::init_vulkan_cuda_resources() {
    if (scene_system.body_count == 0) return;

    const VkDeviceSize bytes =
        VkDeviceSize(scene_system.body_count) * sizeof(Transform);

    for (Workspace& workspace : workspaces) {
        // Allocate exportable memory.
        workspace.Physics_Transforms = rtg.helpers.create_buffer(
            bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            Helpers::Unmapped,
            true
        );

        // Descriptor set was already allocated in init_AVBD().
        VkDescriptorBufferInfo buffer_info{};
        buffer_info.buffer = workspace.Physics_Transforms.handle;
        buffer_info.offset = 0;
        buffer_info.range = bytes;

        VkWriteDescriptorSet write{};
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = workspace.Physics_Transforms_descriptors;
        write.dstBinding = 0;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        write.pBufferInfo = &buffer_info;

        vkUpdateDescriptorSets(rtg.device, 1, &write, 0, nullptr);

        // Export memory handle.
        void *memory_handle = exportMemoryHandle(rtg.device, workspace.Physics_Transforms.allocation.handle);
        
        // Import the ENTIRE allocation into CUDA.
        workspace.Physics_Transforms_cuda_memory = importCudaMemory(memory_handle, workspace.Physics_Transforms.allocation.size);

        closeInteropHandle(memory_handle);

        // Map only the buffer's range within that allocation.
        cudaExternalMemoryBufferDesc mapping{};
        mapping.offset = workspace.Physics_Transforms.allocation.offset;
        mapping.size = bytes;

        void* pointer = nullptr;
        checkCudaErrors(cudaExternalMemoryGetMappedBuffer(
            &pointer,
            workspace.Physics_Transforms_cuda_memory,
            &mapping
        ));

        workspace.Physics_Transforms_cuda_ptr =
            static_cast<Transform*>(pointer);

        // Create an exportable binary semaphore.
        VkExportSemaphoreCreateInfo export_semaphore{};
        export_semaphore.sType =
            VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
        export_semaphore.handleTypes =
            VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;

        VkSemaphoreCreateInfo semaphore_info{};
        semaphore_info.sType =
            VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        semaphore_info.pNext = &export_semaphore;

        VK(vkCreateSemaphore(
            rtg.device,
            &semaphore_info,
            nullptr,
            &workspace.Physics_ready
        ));

        void *semaphore_handle = exportSemaphoreHandle(rtg.device, workspace.Physics_ready);

        // Import the same semaphore into CUDA.
        cudaExternalSemaphoreHandleDesc semaphore_desc{};
        semaphore_desc.type =
            cudaExternalSemaphoreHandleTypeOpaqueWin32;
        semaphore_desc.handle.win32.handle = semaphore_handle;

        cudaError_t semaphore_result = cudaImportExternalSemaphore(
            &workspace.Physics_ready_cuda,
            &semaphore_desc
        );

        closeInteropHandle(semaphore_handle);
        checkCudaErrors(semaphore_result);
    }
}




int AVBD::initCuda(uint8_t *vkDeviceUUID, size_t UUID_SIZE) {
  int current_device = 0;
  int device_count = 0;
  int devices_prohibited = 0;

  cudaDeviceProp deviceProp;
  checkCudaErrors(cudaGetDeviceCount(&device_count));

  if (device_count == 0) {
    fprintf(stderr, "CUDA error: no devices supporting CUDA.\n");
    exit(EXIT_FAILURE);
  }

  // Find the GPU which is selected by Vulkan
  while (current_device < device_count) {
    checkCudaErrors(cudaGetDeviceProperties(&deviceProp, current_device));

    int computeMode = 0;
    checkCudaErrors(cudaDeviceGetAttribute(
        &computeMode,
        cudaDevAttrComputeMode,
        current_device
    ));

    if (computeMode != cudaComputeModeProhibited) {
      // Compare the cuda device UUID with vulkan UUID
      int ret = memcmp((void *)&deviceProp.uuid, vkDeviceUUID, UUID_SIZE);
      if (ret == 0) {
        checkCudaErrors(cudaSetDevice(current_device));
        checkCudaErrors(cudaGetDeviceProperties(&deviceProp, current_device));
        printf("GPU Device %d: \"%s\" with compute capability %d.%d\n\n",
               current_device, deviceProp.name, deviceProp.major,
               deviceProp.minor);

        return current_device;
      }

    } else {
      devices_prohibited++;
    }

    current_device++;
  }

  if (devices_prohibited == device_count) {
    fprintf(stderr,
            "CUDA error:"
            " No Vulkan-CUDA Interop capable GPU found.\n");
    exit(EXIT_FAILURE);
  }

  return -1;
}

