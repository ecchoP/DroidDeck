// Optional Qualcomm ANF (Adreno Neural Fusion) frame generation on top of the upscaler's output:
// one interpolated frame between every two real frames, OFF unless DROIDDECK_ANF_FG=1. libanf.so is
// loaded at run time and never bundled (third_party/anf holds only the BSD-3 headers).
#pragma once

#include <vulkan/vulkan.h>
#include "fsr4_pipeline.h"
#include "fsr4_seam_proto.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct AnfFg AnfFg;

// 1 when DROIDDECK_ANF_FG=1 and libanf.so loaded with GetAnfFunctions. Any failure disables FG for the
// process with one log line; the game then runs exactly as without the feature.
int wl_anf_fg_enabled(void);

// 1 when FG is on and the physical device has the two fd extensions ANF's external memory needs.
int wl_anf_fg_want_fd_exts(const VkExtensionProperties *avail, uint32_t avail_n);

// Post-vkCreateDevice setup (ANF instance, adapter + queue, technique support). NULL = FG off for this device.
AnfFg *wl_anf_fg_device_created(const WlVkDispatch *vk, VkQueue queue, uint32_t queue_family);
void wl_anf_fg_device_destroy(AnfFg *g);

// Swapchain create: 1 = use *out (TRANSFER bits on imageUsage, minImageCount + 1) and track the swapchain;
// 0 = pass pCreateInfo through untouched.
int wl_anf_fg_swapchain_mod(AnfFg *g, const VkSwapchainCreateInfoKHR *in, VkSwapchainCreateInfoKHR *out);
void wl_anf_fg_swapchain_created(AnfFg *g, VkSwapchainKHR sc, const VkSwapchainCreateInfoKHR *ci);
void wl_anf_fg_swapchain_destroy(AnfFg *g, VkSwapchainKHR sc);

// Doorbell capture: records depth blit + motion-vector conversion into the game's command buffer and
// restores every game image to the layout it had. Returns 1 when a capture was recorded.
int wl_anf_fg_capture(AnfFg *g, VkCommandBuffer cb, const WlFsr4FrameDesc *frame);

// Present: 1 = FG presented the generated frame and then the real one; *out_res is the real present's
// result. 0 = pass through untouched.
int wl_anf_fg_present(AnfFg *g, VkQueue queue, const VkPresentInfoKHR *pi,
                      PFN_vkQueuePresentKHR down, VkResult *out_res);

// From vkDestroyImage, so a cached view of a game image goes away with it.
void wl_anf_fg_forget_image(AnfFg *g, VkImage img);

#ifdef __cplusplus
}
#endif
