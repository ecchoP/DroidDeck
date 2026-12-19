// Qualcomm ANF (Adreno Neural Fusion) frame generation on top of the upscaler's output: one
// interpolated frame between every two real frames, presented halfway between them. OFF unless
// DROIDDECK_ANF_FG=1. libanf.so is dlopened at run time and never bundled; the SDK headers in
// third_party/anf are BSD-3 (see third_party/anf/LICENSE-BSD-3-Clause.txt).
//
// Per frame: the doorbell path records depth/motion capture into the game's command buffer; the
// present hook copies the real frame to the FG input color, runs ANF with S_in/S_anf, copies the
// generated frame into an acquired swapchain image, presents it, then presents the real frame.
#define _GNU_SOURCE
#include "anf_fg.h"
#include "dd_upscale_compat.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <time.h>

#define AF_TAG "DroidDeckUpscaleANF"
#define AF_LOGI(...) dd_upscale_log(DD_LOG_INFO, AF_TAG, __VA_ARGS__)
#define AF_LOGW(...) dd_upscale_log(DD_LOG_WARN, AF_TAG, __VA_ARGS__)

#ifndef DD_UPSCALE_NO_ANDROID

#include <ctype.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <unistd.h>

// The vendored ANF headers are C++-flavoured (enum bases, bare tag names). These C11 typedefs name
// the same types; every enum has a : uint32_t / : AnfFlags base, so the uintN_t aliases match the ABI.
typedef struct AnfStructHeader AnfStructHeader;
typedef uint32_t AnfStructType;
typedef uint32_t AnfFormat;
typedef uint32_t AnfResourceType;
typedef uint32_t AnfTechniqueId;
typedef uint32_t AnfResult;
typedef uint32_t AnfClientApi;
typedef uint32_t AnfLogLevel;
typedef uint32_t AnfResourceLabel;
typedef uint32_t AnfDebugOverlayMode;
typedef uint32_t AnfDebugOverlayHudCorner;
typedef uint32_t AnfSRQualityMode;
typedef struct AnfVersion AnfVersion;
typedef struct AnfApplicationInfo AnfApplicationInfo;
typedef struct AnfResourceRequirements AnfResourceRequirements;
typedef struct AnfTechniqueRequirements AnfTechniqueRequirements;
typedef struct AnfDim2D AnfDim2D;
typedef struct AnfFloat2 AnfFloat2;
typedef struct AnfResourceBufferDims AnfResourceBufferDims;
typedef struct AnfResourceTextureDims AnfResourceTextureDims;
typedef struct AnfResourceDesc AnfResourceDesc;
typedef struct AnfResourceParamDesc AnfResourceParamDesc;
typedef struct AnfTechniqueCreateInfo AnfTechniqueCreateInfo;
typedef struct AnfTechniqueDispatchInfo AnfTechniqueDispatchInfo;
typedef struct AnfTechniqueDispatchImmediateInfo AnfTechniqueDispatchImmediateInfo;
typedef struct AnfInstanceCreateInfo AnfInstanceCreateInfo;
typedef struct AnfSRCreateInfo AnfSRCreateInfo;
typedef struct AnfSRDispatch AnfSRDispatch;
typedef struct AnfSRRequirements AnfSRRequirements;
typedef struct AnfFGCreateInfo AnfFGCreateInfo;
typedef struct AnfFGDispatch AnfFGDispatch;
typedef struct AnfFGRequirements AnfFGRequirements;
typedef struct AnfAdapterInfoVulkan AnfAdapterInfoVulkan;
typedef struct AnfQueueInfoVulkan AnfQueueInfoVulkan;
typedef struct AnfTechniqueVulkanApiRequirements AnfTechniqueVulkanApiRequirements;
typedef struct AnfResourceVulkanApiRequirements AnfResourceVulkanApiRequirements;
typedef struct AnfTechniqueVulkanCreateInfo AnfTechniqueVulkanCreateInfo;
typedef struct AnfDebugOverlayConfig AnfDebugOverlayConfig;
typedef struct AnfModelWeightsInfo AnfModelWeightsInfo;
typedef struct AnfFunctions AnfFunctions;

#include "third_party/anf/anf.h"
#include "third_party/anf/anf_types_vk.h"
#include "shaders/anf_mv_prep_spv.h"

#define ANFG_SLOTS 2

typedef struct {
    VkImage img;
    VkDeviceMemory mem;
    VkImageView view;
    VkFormat fmt;
    AnfFormat anf_fmt;
    VkImageUsageFlags usage;
    uint32_t w, h;
    int inited;
} AnfImg;

typedef struct {
    VkFence fence;
    int fence_armed;
    VkSemaphore s_in, s_real, s_anf, s_acq, s_gen;
    VkCommandBuffer cb;     /* step a: real frame -> FG input */
    VkCommandBuffer cb_gen; /* step c: FG output -> acquired image; never re-records cb while it is pending */
} AnfFgSlot;

struct AnfFg {
    WlVkDispatch vk;
    PFN_vkCreateFence CreateFence;
    PFN_vkDestroyFence DestroyFence;
    PFN_vkWaitForFences WaitForFences;
    PFN_vkResetFences ResetFences;
    PFN_vkCreateSemaphore CreateSemaphore;
    PFN_vkDestroySemaphore DestroySemaphore;
    PFN_vkCreateCommandPool CreateCommandPool;
    PFN_vkDestroyCommandPool DestroyCommandPool;
    PFN_vkAllocateCommandBuffers AllocateCommandBuffers;
    PFN_vkFreeCommandBuffers FreeCommandBuffers;
    PFN_vkBeginCommandBuffer BeginCommandBuffer;
    PFN_vkEndCommandBuffer EndCommandBuffer;
    PFN_vkResetCommandBuffer ResetCommandBuffer;
    PFN_vkQueueSubmit QueueSubmit;
    PFN_vkAcquireNextImageKHR AcquireNextImageKHR;
    PFN_vkGetSwapchainImagesKHR GetSwapchainImagesKHR;

    pthread_mutex_t mu;
    VkQueue queue;
    uint32_t queue_family;
    VkCommandPool pool;

    AnfInstance instance;
    AnfTechnique technique;
    uint32_t tech_w, tech_h;
    AnfResourceLabel labels[8];
    uint32_t nlabels;
    struct {
        AnfFormat anf_fmt;
        VkImageUsageFlags usage;
        VkExternalMemoryHandleTypeFlags external;
        int valid;
    } req[4]; /* index: AnfResourceLabel 0..3 */

    VkSwapchainKHR swapchain;
    VkExtent2D extent;
    VkFormat swap_fmt;
    VkImage *swap_images;
    uint32_t swap_image_count;

    AnfImg in_color, depth, mv, out_color;
    int ready;
    int need_reset;

    VkSampler sampler;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl;
    VkPipeline pipe;
    VkDescriptorPool dpool;
    VkDescriptorSet dset;
    int mv_targets_inited;

    VkImageView mv_src_view;
    VkImage mv_src_img;

    AnfFgSlot slots[ANFG_SLOTS];
    uint32_t slot_idx;
    uint64_t cap_tok;
    int cap_tok_valid;
    int captured;

    int64_t prev_present_ns;
    int64_t smooth_ns;
    uint64_t generated, skipped;
    double last_dispatch_ms;
    int64_t last_status_ms;
    int mv_mode_logged;
};

static pthread_mutex_t g_load_mu = PTHREAD_MUTEX_INITIALIZER;
static void *g_lib;
static AnfFunctions g_anf;
static int g_state; /* 0 = off, 1 = on, 2 = disabled after a failure */

static void anf_fail(const char *why) {
    pthread_mutex_lock(&g_load_mu);
    if (g_state != 2) {
        g_state = 2;
        AF_LOGW("frame generation disabled: %s", why);
    }
    pthread_mutex_unlock(&g_load_mu);
}

static int64_t anf_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static void anf_log_cb(AnfLogLevel level, const char *msg) {
    AF_LOGW("libanf: %s", msg ? msg : "");
    (void)level;
}

static int anf_env_on(const char *name) {
    const char *v = getenv(name);
    return v && v[0] == '1' && !v[1];
}

static int anf_mv_unit_uv(void) {
    const char *v = getenv("DROIDDECK_ANF_MV_UNIT");
    return !v || !*v || strcmp(v, "px") != 0;
}

static float anf_mv_sign(void) {
    const char *v = getenv("DROIDDECK_ANF_MV_SIGN");
    return (v && v[0] == '-' && v[1] == '1') ? -1.0f : 1.0f;
}

static int anf_mv_flip_y(void) {
    return anf_env_on("DROIDDECK_ANF_MV_FLIPY");
}

// Wine's desktop helpers (explorer.exe, conhost.exe, ...) create a Vulkan instance too; frame
// generation must only load in the game process.
static char g_anf_cmdline[4097];  // NULs as spaces, for the log
static int anf_proc_is_wine_helper(void) {
    static int cached = -1;
    if (cached >= 0) return cached;
    cached = 0;
    FILE *f = fopen("/proc/self/cmdline", "rb");
    if (!f) return cached;
    char *buf = g_anf_cmdline;
    size_t n = fread(buf, 1, 4096, f);
    fclose(f);
    for (size_t i = 0; i < n; i++) {
        if (buf[i] == '\0') buf[i] = ' ';
    }
    buf[n] = '\0';
    static const char *const helpers[] = {
        "explorer.exe", "conhost.exe", "services.exe", "winedevice.exe",
        "plugplay.exe", "rpcss.exe", "svchost.exe", "steam.exe",
        "steamwebhelper", "wineboot.exe", "start.exe", "cmd.exe",
    };
    for (size_t h = 0; h < sizeof helpers / sizeof helpers[0]; h++) {
        const char *needle = helpers[h];
        size_t nl = strlen(needle);
        int path_only = strcmp(needle, "steam.exe") == 0;
        for (const char *p = buf; *p; p++) {
            size_t i = 0;
            while (i < nl && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) i++;
            if (i != nl) continue;
            if (path_only && p != buf && p[-1] != '\\' && p[-1] != '/' && p[-1] != ' ') continue;
            cached = 1;
            return cached;
        }
    }
    return cached;
}

// DROIDDECK_ANF_FG=1, or the layer's usual DROIDDECK_UPSCALE_/WINLATOR_FSR4_ prefixing.
static int anf_env_enabled(void) {
    int on = anf_env_on("DROIDDECK_ANF_FG");
    if (!on) {
        const char *v = dd_upscale_env("ANF_FG");
        on = v && v[0] == '1' && !v[1];
    }
    if (!on) return 0;
    if (anf_proc_is_wine_helper()) {
        static int logged;
        if (!logged) {
            logged = 1;
            AF_LOGI("frame generation skipped in Wine helper process %.200s", g_anf_cmdline);
        }
        return 0;
    }
    return 1;
}

// Bionic's "(default)" linker namespace refuses a library whose directory is not on its
// ld_library_paths, so libanf.so cannot reach /vendor/lib64/libOpenCL.so until that directory is added.
static void anf_allow_vendor_opencl(void) {
    static int done;
    if (done) return;
    done = 1;
    static const char *const dirs[] = { "/vendor/lib64", "/system/vendor/lib64" };
    char probe[320];
    const char *dir = NULL;
    for (size_t i = 0; i < sizeof dirs / sizeof dirs[0]; i++) {
        snprintf(probe, sizeof probe, "%s/libOpenCL.so", dirs[i]);
        if (access(probe, R_OK) == 0) {
            dir = dirs[i];
            break;
        }
    }
    if (!dir) {
        AF_LOGW("vendor OpenCL: no readable libOpenCL.so under /vendor/lib64 or /system/vendor/lib64; skipped");
        return;
    }
    void (*update)(const char *) =
        (void (*)(const char *))dlsym(RTLD_DEFAULT, "android_update_LD_LIBRARY_PATH");
    if (!update) {
        void *h = dlopen("libdl_android.so", RTLD_NOW | RTLD_LOCAL);
        if (!h) h = dlopen("/system/lib64/libdl_android.so", RTLD_NOW | RTLD_LOCAL);
        if (h) update = (void (*)(const char *))dlsym(h, "android_update_LD_LIBRARY_PATH");
    }
    if (!update) {
        AF_LOGW("vendor OpenCL: android_update_LD_LIBRARY_PATH not found; skipped");
        return;
    }
    const char *cur = getenv("LD_LIBRARY_PATH");
    if (cur && *cur) {
        for (const char *p = cur; p && *p;) {
            const char *sep = strchr(p, ':');
            size_t len = sep ? (size_t)(sep - p) : strlen(p);
            if (len == strlen(dir) && !strncmp(p, dir, len)) {
                AF_LOGI("vendor OpenCL reachable: %s already on the linker path", dir);
                return;
            }
            p = sep ? sep + 1 : NULL;
        }
    }
    char next[4096];
    int n = snprintf(next, sizeof next, "%s%s%s", (cur && *cur) ? cur : "", (cur && *cur) ? ":" : "", dir);
    if (n < 0 || (size_t)n >= sizeof next) {
        AF_LOGW("vendor OpenCL: linker path too long; skipped appending %s", dir);
        return;
    }
    update(next);
    setenv("LD_LIBRARY_PATH", next, 1);
    AF_LOGI("vendor OpenCL reachable: appended %s to the linker path", dir);
}

static int anf_load(void) {
    pthread_mutex_lock(&g_load_mu);
    if (g_state == 1 || g_state == 2) {
        int on = g_state == 1;
        pthread_mutex_unlock(&g_load_mu);
        return on;
    }
    if (!anf_env_enabled()) {
        pthread_mutex_unlock(&g_load_mu);
        return 0;
    }
    char path[640];
    const char *lib = getenv("DROIDDECK_ANF_LIB");
    if (lib && *lib) {
        snprintf(path, sizeof path, "%s", lib);
    } else {
        const char *dir = dd_upscale_dir();
        if (!dir || !*dir) {
            pthread_mutex_unlock(&g_load_mu);
            anf_fail("DROIDDECK_ANF_FG=1 but no DROIDDECK_ANF_LIB and no DROIDDECK_UPSCALE_DIR");
            return 0;
        }
        snprintf(path, sizeof path, "%s/anf/libanf.so", dir);
    }
    anf_allow_vendor_opencl();
    g_lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!g_lib) {
        pthread_mutex_unlock(&g_load_mu);
        anf_fail("libanf.so could not be loaded");
        return 0;
    }
    void (*get_fn)(AnfFunctions *) = (void (*)(AnfFunctions *))dlsym(g_lib, "GetAnfFunctions");
    if (!get_fn) {
        pthread_mutex_unlock(&g_load_mu);
        anf_fail("libanf.so has no GetAnfFunctions");
        return 0;
    }
    memset(&g_anf, 0, sizeof g_anf);
    get_fn(&g_anf);
    if (!g_anf.CreateInstance || !g_anf.DestroyInstance || !g_anf.SetInstanceClientAPIAdapterInfo ||
        !g_anf.IsTechniqueSupported || !g_anf.QueryTechniqueRequirements ||
        !g_anf.QueryTechniqueResourceRequirements || !g_anf.CreateTechnique ||
        !g_anf.DestroyTechnique || !g_anf.DispatchTechnique) {
        pthread_mutex_unlock(&g_load_mu);
        anf_fail("libanf.so GetAnfFunctions returned an incomplete table");
        return 0;
    }
    g_state = 1;
    pthread_mutex_unlock(&g_load_mu);
    AF_LOGI("frame generation enabled (%s) in %.200s", path, g_anf_cmdline);
    return 1;
}

int wl_anf_fg_enabled(void) {
    return anf_load();
}

int wl_anf_fg_want_fd_exts(const VkExtensionProperties *avail, uint32_t avail_n) {
    if (!anf_load()) return 0;
    int have_mem = 0, have_sem = 0;
    for (uint32_t i = 0; i < avail_n; i++) {
        if (!strncmp(avail[i].extensionName, "VK_KHR_external_memory_fd", 25)) have_mem = 1;
        if (!strncmp(avail[i].extensionName, "VK_KHR_external_semaphore_fd", 28)) have_sem = 1;
    }
    return have_mem && have_sem;
}

static VkFormat anf_vk_format(AnfFormat fmt) {
    switch (fmt) {
        case ANF_FORMAT_R8G8B8A8_UNORM: return VK_FORMAT_R8G8B8A8_UNORM;
        case ANF_FORMAT_B10G11R11_UFLOAT: return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
        case ANF_FORMAT_D32_FLOAT: return VK_FORMAT_D32_SFLOAT;
        case ANF_FORMAT_D24S8_UNORM: return VK_FORMAT_D24_UNORM_S8_UINT;
        case ANF_FORMAT_R16G16_FLOAT: return VK_FORMAT_R16G16_SFLOAT;
        case ANF_FORMAT_R16G16B16A16_FLOAT: return VK_FORMAT_R16G16B16A16_SFLOAT;
        default: return VK_FORMAT_UNDEFINED;
    }
}

static int anf_req_has(uint32_t label, AnfFormat fmt, const AnfResourceRequirements *r) {
    for (uint32_t i = 0; i < r->numSupportedFormats; i++)
        if (r->pSupportedFormats[i] == fmt) return 1;
    (void)label;
    return 0;
}

static void anf_bar_asp(const WlVkDispatch *vk, VkCommandBuffer cb, VkImage img, VkImageAspectFlags asp,
                        VkImageLayout oldL, VkImageLayout newL, VkPipelineStageFlags srcS, VkPipelineStageFlags dstS,
                        VkAccessFlags srcA, VkAccessFlags dstA) {
    VkImageMemoryBarrier bar = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = srcA, .dstAccessMask = dstA,
        .oldLayout = oldL, .newLayout = newL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = img,
        .subresourceRange = { asp, 0, 1, 0, 1 },
    };
    vk->CmdPipelineBarrier(cb, srcS, dstS, 0, 0, NULL, 0, NULL, 1, &bar);
}

static void anf_bar(const WlVkDispatch *vk, VkCommandBuffer cb, VkImage img,
                    VkImageLayout oldL, VkImageLayout newL, VkPipelineStageFlags srcS, VkPipelineStageFlags dstS,
                    VkAccessFlags srcA, VkAccessFlags dstA) {
    anf_bar_asp(vk, cb, img, VK_IMAGE_ASPECT_COLOR_BIT, oldL, newL, srcS, dstS, srcA, dstA);
}

static VkImageAspectFlags anf_depth_asp(VkFormat fmt) {
    switch (fmt) {
        case VK_FORMAT_D16_UNORM_S8_UINT:
        case VK_FORMAT_D24_UNORM_S8_UINT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
        default:
            return VK_IMAGE_ASPECT_DEPTH_BIT;
    }
}

static int anf_choose_memory(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits,
                             VkMemoryPropertyFlags need, int device_local) {
    for (int pass = 0; pass < (device_local ? 2 : 1); pass++) {
        for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
            if (!(bits & (1u << i))) continue;
            VkMemoryPropertyFlags f = mp->memoryTypes[i].propertyFlags;
            if ((f & need) != need) continue;
            if (pass == 0 && device_local && !(f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) continue;
            return (int)i;
        }
    }
    return -1;
}

static int anf_img_create(AnfFg *g, AnfImg *im, VkFormat fmt, AnfFormat anf_fmt, uint32_t w, uint32_t h,
                          VkImageUsageFlags usage, VkExternalMemoryHandleTypeFlags external) {
    const WlVkDispatch *vk = &g->vk;
    memset(im, 0, sizeof *im);
    im->fmt = fmt;
    im->anf_fmt = anf_fmt;
    im->usage = usage;
    im->w = w;
    im->h = h;
    VkExternalMemoryImageCreateInfo ext_i = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, .handleTypes = external
    };
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = external ? &ext_i : NULL,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt,
        .extent = { w, h, 1 },
        .mipLevels = 1, .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (vk->CreateImage(vk->device, &ici, NULL, &im->img) != VK_SUCCESS) return 0;
    VkMemoryRequirements mr;
    vk->GetImageMemoryRequirements(vk->device, im->img, &mr);
    VkPhysicalDeviceMemoryProperties mp;
    vk->GetPhysicalDeviceMemoryProperties(vk->phys_dev, &mp);
    int mt = anf_choose_memory(&mp, mr.memoryTypeBits, 0, 1);
    if (mt < 0) {
        vk->DestroyImage(vk->device, im->img, NULL);
        im->img = VK_NULL_HANDLE;
        return 0;
    }
    VkExportMemoryAllocateInfo exp = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, .handleTypes = external
    };
    VkMemoryDedicatedAllocateInfo ded = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        .pNext = external ? &exp : NULL,
        .image = im->img,
    };
    VkMemoryAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &ded,
        .allocationSize = mr.size,
        .memoryTypeIndex = (uint32_t)mt,
    };
    if (vk->AllocateMemory(vk->device, &ai, NULL, &im->mem) != VK_SUCCESS) {
        vk->DestroyImage(vk->device, im->img, NULL);
        im->img = VK_NULL_HANDLE;
        return 0;
    }
    if (vk->BindImageMemory(vk->device, im->img, im->mem, 0) != VK_SUCCESS) {
        vk->FreeMemory(vk->device, im->mem, NULL);
        vk->DestroyImage(vk->device, im->img, NULL);
        im->img = VK_NULL_HANDLE;
        im->mem = VK_NULL_HANDLE;
        return 0;
    }
    VkImageViewCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = im->img, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt,
        .subresourceRange = {
            (fmt == VK_FORMAT_D32_SFLOAT || fmt == VK_FORMAT_D24_UNORM_S8_UINT)
                ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT,
            0, 1, 0, 1
        },
    };
    if (vk->CreateImageView(vk->device, &vci, NULL, &im->view) != VK_SUCCESS) {
        vk->FreeMemory(vk->device, im->mem, NULL);
        vk->DestroyImage(vk->device, im->img, NULL);
        im->img = VK_NULL_HANDLE;
        im->mem = VK_NULL_HANDLE;
        return 0;
    }
    return 1;
}

static void anf_img_destroy(AnfFg *g, AnfImg *im) {
    const WlVkDispatch *vk = &g->vk;
    if (im->view) vk->DestroyImageView(vk->device, im->view, NULL);
    if (im->img) vk->DestroyImage(vk->device, im->img, NULL);
    if (im->mem) vk->FreeMemory(vk->device, im->mem, NULL);
    memset(im, 0, sizeof *im);
}

static int anf_mv_pipe_create(AnfFg *g) {
    const WlVkDispatch *vk = &g->vk;
    VkSamplerCreateInfo sci = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
    };
    if (vk->CreateSampler(vk->device, &sci, NULL, &g->sampler) != VK_SUCCESS) return 0;
    VkDescriptorSetLayoutBinding binds[2] = {
        { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
    };
    VkDescriptorSetLayoutCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 2, .pBindings = binds,
    };
    if (vk->CreateDescriptorSetLayout(vk->device, &dci, NULL, &g->dsl) != VK_SUCCESS) return 0;
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 48 };
    VkPipelineLayoutCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &g->dsl,
        .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr,
    };
    if (vk->CreatePipelineLayout(vk->device, &pci, NULL, &g->pl) != VK_SUCCESS) return 0;
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof anf_mv_prep_spv, .pCode = anf_mv_prep_spv,
    };
    VkShaderModule sm = VK_NULL_HANDLE;
    if (vk->CreateShaderModule(vk->device, &smci, NULL, &sm) != VK_SUCCESS) return 0;
    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                   .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main" },
        .layout = g->pl,
    };
    VkResult r = vk->CreateComputePipelines(vk->device, VK_NULL_HANDLE, 1, &cpci, NULL, &g->pipe);
    vk->DestroyShaderModule(vk->device, sm, NULL);
    if (r != VK_SUCCESS) return 0;
    VkDescriptorPoolSize psizes[2] = {
        { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1 },
        { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1 },
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1, .poolSizeCount = 2, .pPoolSizes = psizes,
    };
    if (vk->CreateDescriptorPool(vk->device, &dpci, NULL, &g->dpool) != VK_SUCCESS) return 0;
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = g->dpool, .descriptorSetCount = 1, .pSetLayouts = &g->dsl,
    };
    return vk->AllocateDescriptorSets(vk->device, &dsai, &g->dset) == VK_SUCCESS;
}

static void anf_mv_pipe_destroy(AnfFg *g) {
    const WlVkDispatch *vk = &g->vk;
    if (g->dpool) vk->DestroyDescriptorPool(vk->device, g->dpool, NULL);
    if (g->pipe) vk->DestroyPipeline(vk->device, g->pipe, NULL);
    if (g->pl) vk->DestroyPipelineLayout(vk->device, g->pl, NULL);
    if (g->dsl) vk->DestroyDescriptorSetLayout(vk->device, g->dsl, NULL);
    if (g->sampler) vk->DestroySampler(vk->device, g->sampler, NULL);
    g->dset = VK_NULL_HANDLE;
    g->dpool = VK_NULL_HANDLE;
    g->pipe = VK_NULL_HANDLE;
    g->pl = VK_NULL_HANDLE;
    g->dsl = VK_NULL_HANDLE;
    g->sampler = VK_NULL_HANDLE;
}

AnfFg *wl_anf_fg_device_created(const WlVkDispatch *vk, VkQueue queue, uint32_t queue_family) {
    if (!anf_load()) return NULL;
    AnfFg *g = (AnfFg *)calloc(1, sizeof *g);
    if (!g) return NULL;
    g->vk = *vk;
    g->queue = queue;
    g->queue_family = queue_family;
    pthread_mutex_init(&g->mu, NULL);

    #define AF_LOAD(name) \
        g->name = (PFN_vk##name)vk->GetDeviceProcAddr(vk->device, "vk" #name)
    AF_LOAD(CreateFence); AF_LOAD(DestroyFence); AF_LOAD(WaitForFences); AF_LOAD(ResetFences);
    AF_LOAD(CreateSemaphore); AF_LOAD(DestroySemaphore);
    AF_LOAD(CreateCommandPool); AF_LOAD(DestroyCommandPool);
    AF_LOAD(AllocateCommandBuffers); AF_LOAD(FreeCommandBuffers);
    AF_LOAD(BeginCommandBuffer); AF_LOAD(EndCommandBuffer); AF_LOAD(ResetCommandBuffer);
    AF_LOAD(QueueSubmit);
    AF_LOAD(AcquireNextImageKHR); AF_LOAD(GetSwapchainImagesKHR);
    #undef AF_LOAD
    if (!g->CreateFence || !g->WaitForFences || !g->CreateSemaphore || !g->CreateCommandPool ||
        !g->BeginCommandBuffer || !g->EndCommandBuffer || !g->AcquireNextImageKHR ||
        !g->GetSwapchainImagesKHR) {
        anf_fail("missing Vulkan entry points for frame generation");
        goto fail;
    }

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = queue_family,
    };
    if (g->CreateCommandPool(vk->device, &cpci, NULL, &g->pool) != VK_SUCCESS) {
        anf_fail("frame generation command pool");
        goto fail;
    }
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = g->pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = ANFG_SLOTS * 2,
    };
    VkCommandBuffer cbs[ANFG_SLOTS * 2];
    memset(cbs, 0, sizeof cbs);
    if (g->AllocateCommandBuffers(vk->device, &cbai, cbs) != VK_SUCCESS) {
        anf_fail("frame generation command buffers");
        goto fail;
    }
    for (int i = 0; i < ANFG_SLOTS; i++) {
        g->slots[i].cb = cbs[2 * i];
        g->slots[i].cb_gen = cbs[2 * i + 1];
    }
    for (int i = 0; i < ANFG_SLOTS; i++) {
        AnfFgSlot *s = &g->slots[i];
        VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        VkSemaphoreCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
        if (g->CreateFence(vk->device, &fci, NULL, &s->fence) != VK_SUCCESS ||
            g->CreateSemaphore(vk->device, &sci, NULL, &s->s_in) != VK_SUCCESS ||
            g->CreateSemaphore(vk->device, &sci, NULL, &s->s_real) != VK_SUCCESS ||
            g->CreateSemaphore(vk->device, &sci, NULL, &s->s_anf) != VK_SUCCESS ||
            g->CreateSemaphore(vk->device, &sci, NULL, &s->s_acq) != VK_SUCCESS ||
            g->CreateSemaphore(vk->device, &sci, NULL, &s->s_gen) != VK_SUCCESS) {
            anf_fail("frame generation sync objects");
            goto fail;
        }
    }
    if (!anf_mv_pipe_create(g)) {
        anf_fail("motion-vector pass");
        goto fail;
    }

    AnfInstanceCreateInfo ici = {
        .header = { ANF_STYPE_INSTANCE_CREATE_INFO, NULL },
        .logMessageCallback = anf_log_cb,
        .logLevel = ANF_LOG_LEVEL_WARNING,
        .flags = 0,
        .clientApi = ANF_CLIENT_API_VULKAN,
        .pApplicationInfo = NULL,
    };
    if (g_anf.CreateInstance(&ici, &g->instance) != ANF_RESULT_SUCCESS) {
        anf_fail("AnfCreateInstance");
        goto fail;
    }
    AnfAdapterInfoVulkan adapter = {
        .header = { ANF_STYPE_ADAPTER_INFO_VULKAN, NULL },
        .instance = vk->instance,
        .physicalDevice = vk->phys_dev,
        .device = vk->device,
    };
    VkQueue q = queue;
    uint32_t qf = queue_family;
    AnfQueueInfoVulkan queue_info = {
        .header = { ANF_STYPE_QUEUE_INFO_VULKAN, &adapter.header },
        .numQueues = 1, .pQueues = &q, .pQueueFamilyIndices = &qf,
    };
    adapter.header.pNext = &queue_info.header;
    if (g_anf.SetInstanceClientAPIAdapterInfo(g->instance, &adapter.header) != ANF_RESULT_SUCCESS) {
        anf_fail("AnfSetInstanceClientAPIAdapterInfo");
        goto fail;
    }
    if (g_anf.IsTechniqueSupported(g->instance, ANF_TECHNIQUE_ID_FG_TEMPORAL, &adapter.header) != ANF_RESULT_SUCCESS) {
        anf_fail("ANF_TECHNIQUE_ID_FG_TEMPORAL is not supported on this device");
        goto fail;
    }

    const AnfTechniqueRequirements *treq = NULL;
    if (g_anf.QueryTechniqueRequirements(g->instance, ANF_TECHNIQUE_ID_FG_TEMPORAL, &treq) != ANF_RESULT_SUCCESS ||
        !treq) {
        anf_fail("AnfQueryTechniqueRequirements");
        goto fail;
    }
    g->nlabels = treq->numRequiredResources < 8 ? treq->numRequiredResources : 8u;
    for (uint32_t i = 0; i < g->nlabels; i++) g->labels[i] = treq->pRequiredResources[i];
    for (uint32_t label = 0; label < 4; label++) {
        const AnfResourceRequirements *rr = NULL;
        if (g_anf.QueryTechniqueResourceRequirements(g->instance, ANF_TECHNIQUE_ID_FG_TEMPORAL,
                                                     (AnfResourceLabel)label, &rr) != ANF_RESULT_SUCCESS || !rr) {
            anf_fail("AnfQueryTechniqueResourceRequirements");
            goto fail;
        }
        // On this driver the requirements header comes back with type == 0; only NULL is fatal.
        const AnfResourceVulkanApiRequirements *vr =
            (const AnfResourceVulkanApiRequirements *)rr->pClientApiRequirements;
        g->req[label].usage = vr ? vr->imageUsageFlags : 0u;
        g->req[label].external = vr ? vr->externalMemoryType : 0u;
        g->req[label].valid = 1;
        g->req[label].anf_fmt = ANF_FORMAT_UNKNOWN;
        if (label == ANF_RESOURCE_LABEL_MOTION_VECTORS) {
            if (!anf_req_has(label, ANF_FORMAT_R16G16_FLOAT, rr)) {
                anf_fail("ANF does not accept R16G16 motion vectors");
                goto fail;
            }
            g->req[label].anf_fmt = ANF_FORMAT_R16G16_FLOAT;
        } else if (label == ANF_RESOURCE_LABEL_DEPTH) {
            if (anf_req_has(label, ANF_FORMAT_D32_FLOAT, rr)) g->req[label].anf_fmt = ANF_FORMAT_D32_FLOAT;
            else if (anf_req_has(label, ANF_FORMAT_D24S8_UNORM, rr)) g->req[label].anf_fmt = ANF_FORMAT_D24S8_UNORM;
            else {
                anf_fail("ANF accepts no depth format the layer can blit into");
                goto fail;
            }
        } else {
            static const AnfFormat color_pref[] = {
                ANF_FORMAT_R8G8B8A8_UNORM, ANF_FORMAT_R16G16B16A16_FLOAT, ANF_FORMAT_B10G11R11_UFLOAT
            };
            for (size_t k = 0; k < sizeof color_pref / sizeof color_pref[0] && g->req[label].anf_fmt == ANF_FORMAT_UNKNOWN; k++)
                if (anf_req_has(label, color_pref[k], rr)) g->req[label].anf_fmt = color_pref[k];
            for (uint32_t k = 0; k < rr->numSupportedFormats && g->req[label].anf_fmt == ANF_FORMAT_UNKNOWN; k++)
                if (anf_vk_format(rr->pSupportedFormats[k]) != VK_FORMAT_UNDEFINED)
                    g->req[label].anf_fmt = rr->pSupportedFormats[k];
            if (g->req[label].anf_fmt == ANF_FORMAT_UNKNOWN) {
                anf_fail("ANF accepts no color format");
                goto fail;
            }
        }
    }
    if (!g->mv_mode_logged) {
        g->mv_mode_logged = 1;
        AF_LOGI("motion vectors: %s, sign %.0f, flip_y %d",
                anf_mv_unit_uv() ? "uv" : "px", (double)anf_mv_sign(), anf_mv_flip_y());
    }
    return g;

fail:
    wl_anf_fg_device_destroy(g);
    return NULL;
}

void wl_anf_fg_device_destroy(AnfFg *g) {
    if (!g) return;
    const WlVkDispatch *vk = &g->vk;
    for (int i = 0; i < ANFG_SLOTS; i++) {
        AnfFgSlot *s = &g->slots[i];
        if (s->fence_armed && g->WaitForFences)
            g->WaitForFences(vk->device, 1, &s->fence, VK_TRUE, 1000000000ULL);
        if (s->fence && g->DestroyFence) g->DestroyFence(vk->device, s->fence, NULL);
        if (s->s_in && g->DestroySemaphore) {
            g->DestroySemaphore(vk->device, s->s_in, NULL);
            g->DestroySemaphore(vk->device, s->s_real, NULL);
            g->DestroySemaphore(vk->device, s->s_anf, NULL);
            g->DestroySemaphore(vk->device, s->s_acq, NULL);
            g->DestroySemaphore(vk->device, s->s_gen, NULL);
        }
    }
    anf_mv_pipe_destroy(g);
    anf_img_destroy(g, &g->in_color);
    anf_img_destroy(g, &g->depth);
    anf_img_destroy(g, &g->mv);
    anf_img_destroy(g, &g->out_color);
    if (g->mv_src_view) vk->DestroyImageView(vk->device, g->mv_src_view, NULL);
    free(g->swap_images);
    if (g->technique) g_anf.DestroyTechnique(g->instance, g->technique);
    if (g->instance) g_anf.DestroyInstance(g->instance);
    if (g->pool && g->DestroyCommandPool) g->DestroyCommandPool(vk->device, g->pool, NULL);
    pthread_mutex_destroy(&g->mu);
    free(g);
}

int wl_anf_fg_swapchain_mod(AnfFg *g, const VkSwapchainCreateInfoKHR *in, VkSwapchainCreateInfoKHR *out) {
    if (!g || !in || !out || !anf_load()) return 0;
    PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR caps_fn = g->vk.GetPhysicalDeviceSurfaceCapabilitiesKHR;
    if (!caps_fn) {
        anf_fail("vkGetPhysicalDeviceSurfaceCapabilitiesKHR is unavailable");
        return 0;
    }
    VkSurfaceCapabilitiesKHR caps;
    memset(&caps, 0, sizeof caps);
    if (caps_fn(g->vk.phys_dev, in->surface, &caps) != VK_SUCCESS) {
        anf_fail("vkGetPhysicalDeviceSurfaceCapabilitiesKHR failed");
        return 0;
    }
    VkImageUsageFlags want = in->imageUsage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if ((caps.supportedUsageFlags & want) != want) {
        anf_fail("the surface cannot take TRANSFER_SRC/TRANSFER_DST images");
        return 0;
    }
    uint32_t count = in->minImageCount + 1u;
    if (caps.maxImageCount != 0u && count > caps.maxImageCount) count = caps.maxImageCount;
    *out = *in;
    out->imageUsage = want;
    out->minImageCount = count;
    return 1;
}

static int anf_ensure_technique(AnfFg *g, uint32_t w, uint32_t h) {
    if (g->technique && g->tech_w == w && g->tech_h == h) return 1;
    if (g->technique) {
        g_anf.DestroyTechnique(g->instance, g->technique);
        g->technique = NULL;
    }
    AnfTechniqueVulkanCreateInfo vci = { .header = { ANF_STYPE_TECHNIQUE_VULKAN_CREATE_INFO, NULL } };
    AnfFGCreateInfo fci = {
        .header = { ANF_STYPE_FG_CREATE_INFO, NULL },
        .inputSize = { w, h },
    };
    AnfTechniqueCreateInfo ci = {
        .header = { ANF_STYPE_TECHNIQUE_CREATE_INFO, NULL },
        .techniqueId = ANF_TECHNIQUE_ID_FG_TEMPORAL,
        .flags = ANF_TECHNIQUE_CREATE_FLAG_DISPATCH_IMMEDIATE,
        .maxInFlight = ANFG_SLOTS,
        .pClientApiCreateInfo = &vci.header,
        .pTechniqueGroupCreateInfo = &fci.header,
    };
    if (g_anf.CreateTechnique(g->instance, &ci, &g->technique) != ANF_RESULT_SUCCESS) {
        anf_fail("AnfCreateTechnique");
        return 0;
    }
    g->tech_w = w;
    g->tech_h = h;
    g->need_reset = 1;
    return 1;
}

void wl_anf_fg_swapchain_created(AnfFg *g, VkSwapchainKHR sc, const VkSwapchainCreateInfoKHR *ci) {
    if (!g || !sc || !ci) return;
    const WlVkDispatch *vk = &g->vk;
    pthread_mutex_lock(&g->mu);
    for (int i = 0; i < ANFG_SLOTS; i++) {
        AnfFgSlot *s = &g->slots[i];
        if (s->fence_armed && g->WaitForFences(vk->device, 1, &s->fence, VK_TRUE, 1000000000ULL) == VK_SUCCESS) {
            g->ResetFences(vk->device, 1, &s->fence);
            s->fence_armed = 0;
        }
    }
    anf_img_destroy(g, &g->in_color);
    anf_img_destroy(g, &g->depth);
    anf_img_destroy(g, &g->mv);
    anf_img_destroy(g, &g->out_color);
    free(g->swap_images);
    g->swap_images = NULL;
    g->swap_image_count = 0;
    g->ready = 0;
    g->captured = 0;
    g->swapchain = sc;
    g->extent = ci->imageExtent;
    g->swap_fmt = ci->imageFormat;

    uint32_t w = ci->imageExtent.width, h = ci->imageExtent.height;
    if (!w || !h || !anf_ensure_technique(g, w, h)) {
        pthread_mutex_unlock(&g->mu);
        return;
    }
    AnfFormat in_fmt = g->req[ANF_RESOURCE_LABEL_INPUT_COLOR].anf_fmt;
    AnfFormat out_fmt = g->req[ANF_RESOURCE_LABEL_OUTPUT_COLOR].anf_fmt;
    AnfFormat dep_fmt = g->req[ANF_RESOURCE_LABEL_DEPTH].anf_fmt;
    AnfFormat mv_fmt = g->req[ANF_RESOURCE_LABEL_MOTION_VECTORS].anf_fmt;
    int ok =
        anf_img_create(g, &g->in_color, anf_vk_format(in_fmt), in_fmt, w, h,
                       g->req[ANF_RESOURCE_LABEL_INPUT_COLOR].usage | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                       g->req[ANF_RESOURCE_LABEL_INPUT_COLOR].external) &&
        anf_img_create(g, &g->depth, anf_vk_format(dep_fmt), dep_fmt, w, h,
                       g->req[ANF_RESOURCE_LABEL_DEPTH].usage | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                       g->req[ANF_RESOURCE_LABEL_DEPTH].external) &&
        anf_img_create(g, &g->mv, anf_vk_format(mv_fmt), mv_fmt, w, h,
                       g->req[ANF_RESOURCE_LABEL_MOTION_VECTORS].usage | VK_IMAGE_USAGE_STORAGE_BIT,
                       g->req[ANF_RESOURCE_LABEL_MOTION_VECTORS].external) &&
        anf_img_create(g, &g->out_color, anf_vk_format(out_fmt), out_fmt, w, h,
                       g->req[ANF_RESOURCE_LABEL_OUTPUT_COLOR].usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                       g->req[ANF_RESOURCE_LABEL_OUTPUT_COLOR].external);
    if (!ok) {
        anf_fail("FG image creation");
        anf_img_destroy(g, &g->in_color);
        anf_img_destroy(g, &g->depth);
        anf_img_destroy(g, &g->mv);
        anf_img_destroy(g, &g->out_color);
        pthread_mutex_unlock(&g->mu);
        return;
    }
    uint32_t n = 0;
    if (g->GetSwapchainImagesKHR(vk->device, sc, &n, NULL) != VK_SUCCESS || !n) {
        anf_fail("vkGetSwapchainImagesKHR");
        anf_img_destroy(g, &g->in_color);
        anf_img_destroy(g, &g->depth);
        anf_img_destroy(g, &g->mv);
        anf_img_destroy(g, &g->out_color);
        pthread_mutex_unlock(&g->mu);
        return;
    }
    g->swap_images = (VkImage *)calloc(n, sizeof(VkImage));
    if (!g->swap_images ||
        g->GetSwapchainImagesKHR(vk->device, sc, &n, g->swap_images) != VK_SUCCESS) {
        anf_fail("vkGetSwapchainImagesKHR");
        free(g->swap_images);
        g->swap_images = NULL;
        anf_img_destroy(g, &g->in_color);
        anf_img_destroy(g, &g->depth);
        anf_img_destroy(g, &g->mv);
        anf_img_destroy(g, &g->out_color);
        pthread_mutex_unlock(&g->mu);
        return;
    }
    g->swap_image_count = n;
    g->mv_targets_inited = 0;
    g->ready = 1;
    pthread_mutex_unlock(&g->mu);
}

void wl_anf_fg_swapchain_destroy(AnfFg *g, VkSwapchainKHR sc) {
    if (!g) return;
    const WlVkDispatch *vk = &g->vk;
    pthread_mutex_lock(&g->mu);
    if (g->swapchain != sc) {
        pthread_mutex_unlock(&g->mu);
        return;
    }
    for (int i = 0; i < ANFG_SLOTS; i++) {
        AnfFgSlot *s = &g->slots[i];
        if (s->fence_armed && g->WaitForFences(vk->device, 1, &s->fence, VK_TRUE, 1000000000ULL) == VK_SUCCESS) {
            g->ResetFences(vk->device, 1, &s->fence);
            s->fence_armed = 0;
        }
    }
    anf_img_destroy(g, &g->in_color);
    anf_img_destroy(g, &g->depth);
    anf_img_destroy(g, &g->mv);
    anf_img_destroy(g, &g->out_color);
    free(g->swap_images);
    g->swap_images = NULL;
    g->swap_image_count = 0;
    g->swapchain = VK_NULL_HANDLE;
    g->ready = 0;
    g->captured = 0;
    pthread_mutex_unlock(&g->mu);
}

void wl_anf_fg_forget_image(AnfFg *g, VkImage img) {
    if (!g || !img) return;
    pthread_mutex_lock(&g->mu);
    if (g->mv_src_img == img) {
        if (g->mv_src_view) {
            g->vk.DestroyImageView(g->vk.device, g->mv_src_view, NULL);
            g->mv_src_view = VK_NULL_HANDLE;
        }
        g->mv_src_img = VK_NULL_HANDLE;
    }
    pthread_mutex_unlock(&g->mu);
}

int wl_anf_fg_capture(AnfFg *g, VkCommandBuffer cb, const WlFsr4FrameDesc *frame) {
    if (!g || !cb || !frame) return 0;
    const WlVkDispatch *vk = &g->vk;
    pthread_mutex_lock(&g->mu);
    if (!g->ready) {
        pthread_mutex_unlock(&g->mu);
        return 0;
    }
    VkImage depth_img = (VkImage)(uintptr_t)frame->depth.vk_image;
    VkImage mv_img = (VkImage)(uintptr_t)frame->motion.vk_image;
    if (!depth_img || !mv_img || !frame->render_w || !frame->render_h) {
        pthread_mutex_unlock(&g->mu);
        return 0;
    }
    if (g->cap_tok_valid && !wl_retire_done(vk->retire, g->cap_tok)) {
        static int logged;
        if (!logged) {
            logged = 1;
            AF_LOGW("capture skipped: the previous capture's command buffer is still in flight");
        }
        pthread_mutex_unlock(&g->mu);
        return 0;
    }
    VkFormat dep_fmt = (VkFormat)frame->depth.vk_format;
    if (dep_fmt == VK_FORMAT_UNDEFINED) {
        wl_fsr4_lookup_image_info(vk->device, depth_img, &dep_fmt, NULL, NULL, NULL);
    }
    VkFormat mv_fmt = (VkFormat)frame->motion.vk_format;
    if (mv_fmt == VK_FORMAT_UNDEFINED) {
        wl_fsr4_lookup_image_info(vk->device, mv_img, &mv_fmt, NULL, NULL, NULL);
    }
    if (dep_fmt == VK_FORMAT_UNDEFINED || mv_fmt == VK_FORMAT_UNDEFINED) {
        pthread_mutex_unlock(&g->mu);
        return 0;
    }
    VkFormatProperties dep_fp, depth_fp;
    memset(&dep_fp, 0, sizeof dep_fp);
    memset(&depth_fp, 0, sizeof depth_fp);
    vk->GetPhysicalDeviceFormatProperties(vk->phys_dev, dep_fmt, &dep_fp);
    vk->GetPhysicalDeviceFormatProperties(vk->phys_dev, g->depth.fmt, &depth_fp);
    if (!(dep_fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) ||
        !(depth_fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT)) {
        pthread_mutex_unlock(&g->mu);
        anf_fail("the game's depth format cannot blit into the FG depth image");
        return 0;
    }
    if (g->mv_src_img != mv_img) {
        if (g->mv_src_view) vk->DestroyImageView(vk->device, g->mv_src_view, NULL);
        g->mv_src_view = VK_NULL_HANDLE;
        g->mv_src_img = VK_NULL_HANDLE;
        VkImageViewCreateInfo vci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = mv_img, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = mv_fmt,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
        };
        if (vk->CreateImageView(vk->device, &vci, NULL, &g->mv_src_view) != VK_SUCCESS) {
            pthread_mutex_unlock(&g->mu);
            anf_fail("motion-vector image view");
            return 0;
        }
        g->mv_src_img = mv_img;
    }

    VkDescriptorImageInfo mv_ii = { g->sampler, g->mv_src_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo out_ii = { VK_NULL_HANDLE, g->mv.view, VK_IMAGE_LAYOUT_GENERAL };
    VkWriteDescriptorSet w[2] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g->dset, .dstBinding = 0,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &mv_ii },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g->dset, .dstBinding = 1,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &out_ii },
    };
    vk->UpdateDescriptorSets(vk->device, 2, w, 0, NULL);

    VkImageLayout d_old = frame->depth.vk_layout
                              ? (VkImageLayout)frame->depth.vk_layout
                              : VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    VkImageLayout m_old = frame->motion.vk_layout
                              ? (VkImageLayout)frame->motion.vk_layout
                              : VK_IMAGE_LAYOUT_GENERAL;
    VkImageAspectFlags d_asp = anf_depth_asp(dep_fmt);
    uint32_t rw = frame->render_w, rh = frame->render_h;

    anf_bar_asp(vk, cb, depth_img, d_asp, d_old, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    anf_bar_asp(vk, cb, g->depth.img, VK_IMAGE_ASPECT_DEPTH_BIT,
                g->depth.inited ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                g->depth.inited ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                g->depth.inited ? VK_ACCESS_SHADER_READ_BIT : 0, VK_ACCESS_TRANSFER_WRITE_BIT);
    VkImageBlit blit = {
        .srcSubresource = { d_asp, 0, 0, 1 },
        .srcOffsets = { { (int32_t)frame->depth.subrect_x, (int32_t)frame->depth.subrect_y, 0 },
                        { (int32_t)(frame->depth.subrect_x + rw), (int32_t)(frame->depth.subrect_y + rh), 1 } },
        .dstSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1 },
        .dstOffsets = { { 0, 0, 0 }, { (int32_t)g->extent.width, (int32_t)g->extent.height, 1 } },
    };
    vk->CmdBlitImage(cb, depth_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     g->depth.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);
    anf_bar_asp(vk, cb, g->depth.img, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    g->depth.inited = 1;

    anf_bar(vk, cb, mv_img, m_old, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    anf_bar(vk, cb, g->mv.img,
            g->mv_targets_inited ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_GENERAL,
            g->mv_targets_inited ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            g->mv_targets_inited ? VK_ACCESS_SHADER_READ_BIT : 0, VK_ACCESS_SHADER_WRITE_BIT);

    int disp_res_mv = (frame->flags & WLFSR4_FLAG_DISPLAY_RES_MV) != 0;
    float src_w = (float)(disp_res_mv ? frame->output_w : rw);
    float src_h = (float)(disp_res_mv ? frame->output_h : rh);
    if (src_w < 1.f) src_w = 1.f;
    if (src_h < 1.f) src_h = 1.f;
    struct {
        float src[4];
        float base[4];
        float mode[4];
    } pc = {
        .src = { src_w, src_h, (float)g->extent.width, (float)g->extent.height },
        .base = { (float)frame->motion.subrect_x, (float)frame->motion.subrect_y,
                  frame->mv_scale_x != 0.f ? frame->mv_scale_x : 1.f,
                  frame->mv_scale_y != 0.f ? frame->mv_scale_y : 1.f },
        .mode = { anf_mv_sign(), anf_mv_flip_y() ? 1.f : 0.f, anf_mv_unit_uv() ? 1.f : 0.f, 0.f },
    };
    vk->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g->pipe);
    vk->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g->pl, 0, 1, &g->dset, 0, NULL);
    vk->CmdPushConstants(cb, g->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vk->CmdDispatch(cb, (g->extent.width + 7u) / 8u, (g->extent.height + 7u) / 8u, 1u);
    g->mv_targets_inited = 1;

    anf_bar_asp(vk, cb, depth_img, d_asp, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, d_old,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    anf_bar(vk, cb, mv_img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, m_old,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);

    g->cap_tok = wl_retire_mark(vk->retire, cb);
    g->cap_tok_valid = 1;
    g->captured = 1;
    pthread_mutex_unlock(&g->mu);
    return 1;
}

static int anf_submit(AnfFg *g, VkQueue q, VkCommandBuffer cb,
                      uint32_t n_wait, const VkSemaphore *waits, const VkPipelineStageFlags *stages,
                      uint32_t n_sig, const VkSemaphore *sigs, VkFence fence) {
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount = n_wait, .pWaitSemaphores = waits, .pWaitDstStageMask = stages,
        .commandBufferCount = cb ? 1u : 0u, .pCommandBuffers = cb ? &cb : NULL,
        .signalSemaphoreCount = n_sig, .pSignalSemaphores = sigs,
    };
    return g->QueueSubmit(q, 1, &si, fence) == VK_SUCCESS;
}

static void anf_copy_color(AnfFg *g, VkCommandBuffer cb, VkImage src, VkFormat src_fmt,
                           VkImage dst, VkFormat dst_fmt, uint32_t w, uint32_t h) {
    const WlVkDispatch *vk = &g->vk;
    if (src_fmt == dst_fmt) {
        VkImageCopy copy = {
            .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .srcOffset = { 0, 0, 0 },
            .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .dstOffset = { 0, 0, 0 },
            .extent = { w, h, 1 },
        };
        vk->CmdCopyImage(cb, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    } else {
        VkImageBlit blit = {
            .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .srcOffsets = { { 0, 0, 0 }, { (int32_t)w, (int32_t)h, 1 } },
            .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .dstOffsets = { { 0, 0, 0 }, { (int32_t)w, (int32_t)h, 1 } },
        };
        vk->CmdBlitImage(cb, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);
    }
}

// The real frame (PRESENT_SRC) -> FG input color (GENERAL); both are left for the next consumer.
static void record_real_to_fg(AnfFg *g, VkCommandBuffer cb, VkImage swap_img) {
    const WlVkDispatch *vk = &g->vk;
    anf_bar(vk, cb, swap_img, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    anf_bar(vk, cb, g->in_color.img,
            g->in_color.inited ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            g->in_color.inited ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            g->in_color.inited ? VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT : 0,
            VK_ACCESS_TRANSFER_WRITE_BIT);
    anf_copy_color(g, cb, swap_img, g->swap_fmt, g->in_color.img, g->in_color.fmt,
                   g->extent.width, g->extent.height);
    anf_bar(vk, cb, swap_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    anf_bar(vk, cb, g->in_color.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    g->in_color.inited = 1;
}

// The ANF output (GENERAL) -> the acquired swapchain image (PRESENT_SRC).
static void record_fg_to_gen(AnfFg *g, VkCommandBuffer cb, VkImage dst_img) {
    const WlVkDispatch *vk = &g->vk;
    anf_bar(vk, cb, g->out_color.img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    anf_bar(vk, cb, dst_img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, VK_ACCESS_TRANSFER_WRITE_BIT);
    anf_copy_color(g, cb, g->out_color.img, g->out_color.fmt, dst_img, g->swap_fmt,
                   g->extent.width, g->extent.height);
    anf_bar(vk, cb, dst_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    anf_bar(vk, cb, g->out_color.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
}

static void anf_log_status(AnfFg *g) {
    int64_t now = anf_now_ns() / 1000000LL;
    if (g->last_status_ms && now - g->last_status_ms < 1000) return;
    g->last_status_ms = now;
    AF_LOGI("fg_on=1 generated=%llu skipped=%llu anf_dispatch_ms=%.2f",
            (unsigned long long)g->generated, (unsigned long long)g->skipped, g->last_dispatch_ms);
}

int wl_anf_fg_present(AnfFg *g, VkQueue queue, const VkPresentInfoKHR *pi,
                      PFN_vkQueuePresentKHR down, VkResult *out_res) {
    if (!g || !pi || !down || !out_res) return 0;
    pthread_mutex_lock(&g->mu);
    if (!g->ready || !g->captured || pi->swapchainCount != 1 || !pi->pSwapchains ||
        pi->pSwapchains[0] != g->swapchain || !pi->pImageIndices) {
        pthread_mutex_unlock(&g->mu);
        return 0;
    }
    g->captured = 0;
    const WlVkDispatch *vk = &g->vk;
    AnfFgSlot *s = &g->slots[g->slot_idx];
    g->slot_idx ^= 1u;
    if (s->fence_armed) {
        g->WaitForFences(vk->device, 1, &s->fence, VK_TRUE, 1000000000ULL);
        g->ResetFences(vk->device, 1, &s->fence);
        s->fence_armed = 0;
    }
    VkImage swap_img = pi->pImageIndices[0] < g->swap_image_count
                           ? g->swap_images[pi->pImageIndices[0]] : VK_NULL_HANDLE;
    if (!swap_img) {
        pthread_mutex_unlock(&g->mu);
        return 0;
    }
    VkPipelineStageFlags all = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;

    // a. real frame -> FG input color; S_in for ANF, S_real for the real present later.
    g->ResetCommandBuffer(s->cb, 0);
    {
        VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        if (g->BeginCommandBuffer(s->cb, &bi) != VK_SUCCESS) {
            pthread_mutex_unlock(&g->mu);
            return 0;
        }
        record_real_to_fg(g, s->cb, swap_img);
        g->EndCommandBuffer(s->cb);
    }
    const VkSemaphore in_sig[2] = { s->s_in, s->s_real };
    VkPipelineStageFlags wait_stages[16];
    uint32_t n_wait = pi->waitSemaphoreCount;
    if (n_wait > 16) {
        pthread_mutex_unlock(&g->mu);
        return 0;
    }
    for (uint32_t i = 0; i < n_wait; i++) wait_stages[i] = all;
    if (!anf_submit(g, queue, s->cb, n_wait, pi->pWaitSemaphores, wait_stages,
                    2, in_sig, VK_NULL_HANDLE)) {
        pthread_mutex_unlock(&g->mu);
        VkResult r = down(queue, pi);
        *out_res = r;
        return 1;
    }

    // b. ANF immediate dispatch on the graphics queue.
    AnfResourceParamDesc res[8];
    uint32_t nres = 0;
    for (uint32_t i = 0; i < g->nlabels && nres < 8; i++) {
        AnfResourceLabel label = g->labels[i];
        AnfImg *im = label == ANF_RESOURCE_LABEL_INPUT_COLOR ? &g->in_color
                   : label == ANF_RESOURCE_LABEL_DEPTH ? &g->depth
                   : label == ANF_RESOURCE_LABEL_MOTION_VECTORS ? &g->mv
                   : label == ANF_RESOURCE_LABEL_OUTPUT_COLOR ? &g->out_color : NULL;
        if (!im || !im->img) continue;
        AnfResourceParamDesc *d = &res[nres++];
        memset(d, 0, sizeof *d);
        d->header.type = ANF_STYPE_RESOURCE_PARAM_DESC;
        d->resourceLabel = label;
        d->resourceDesc.header.type = ANF_STYPE_RESOURCE_DESC;
        d->resourceDesc.type = ANF_RESOURCE_TYPE_TEXTURE2D;
        d->resourceDesc.format = im->anf_fmt;
        d->resourceDesc.layout = (uint32_t)VK_IMAGE_LAYOUT_GENERAL;
        d->resourceDesc.textureDims.width = im->w;
        d->resourceDesc.textureDims.height = im->h;
        d->resourceDesc.textureDims.numArrayLayers = 1;
        d->resourceDesc.textureDims.mipCount = 1;
        d->resourceDesc.resource = (AnfClientResource)im->img;
    }
    AnfClientSyncObject anf_in = (AnfClientSyncObject)s->s_in;
    AnfClientSyncObject anf_out = (AnfClientSyncObject)s->s_anf;
    AnfTechniqueDispatchImmediateInfo imm = {
        .header = { ANF_STYPE_TECHNIQUE_DISPATCH_IMMEDIATE_INFO, NULL },
        .pWaitSyncObjects = &anf_in, .numWaitSyncObjects = 1,
        .pSignalSyncObjects = &anf_out, .numSignalSyncObjects = 1,
    };
    AnfFGDispatch fg_disp = { .header = { ANF_STYPE_FG_DISPATCH, NULL } };
    int64_t now_ns = anf_now_ns();
    int reset = g->need_reset || g->prev_present_ns == 0 ||
                now_ns - g->prev_present_ns > 200000000LL;
    AnfTechniqueDispatchInfo disp = {
        .header = { ANF_STYPE_TECHNIQUE_DISPATCH_INFO, &imm.header },
        .commandList = NULL,
        .pResources = res, .numResources = nres,
        .reset = reset ? ANF_TRUE : ANF_FALSE,
        .pTechniqueGroupDispatchInfo = &fg_disp.header,
    };
    g->need_reset = 0;
    int64_t t0 = anf_now_ns();
    AnfResult ar = g_anf.DispatchTechnique(g->technique, &disp);
    g->last_dispatch_ms = (double)(anf_now_ns() - t0) * 1e-6;
    int generated = 0;
    int64_t t_gen = 0;
    VkSemaphore pending[2];
    uint32_t npend = 0;
    if (ar == ANF_RESULT_SUCCESS) {
        // c. acquire + copy the generated frame into that swapchain image.
        uint32_t gen_idx = 0;
        VkResult acq = g->AcquireNextImageKHR(vk->device, g->swapchain, 0, s->s_acq, VK_NULL_HANDLE, &gen_idx);
        int have_gen = (acq == VK_SUCCESS || acq == VK_SUBOPTIMAL_KHR) && gen_idx < g->swap_image_count;
        if (have_gen) {
            VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
            g->ResetCommandBuffer(s->cb_gen, 0);
            if (g->BeginCommandBuffer(s->cb_gen, &bi) != VK_SUCCESS) have_gen = 0;
            if (have_gen) {
                record_fg_to_gen(g, s->cb_gen, g->swap_images[gen_idx]);
                g->EndCommandBuffer(s->cb_gen);
            }
        }
        if (have_gen) {
            const VkSemaphore b_wait[2] = { s->s_anf, s->s_acq };
            const VkPipelineStageFlags b_stages[2] = { all, all };
            const VkSemaphore b_sig = s->s_gen;
            if (anf_submit(g, queue, s->cb_gen, 2, b_wait, b_stages, 1, &b_sig, VK_NULL_HANDLE)) {
                VkPresentInfoKHR gen_pi = *pi;
                gen_pi.pNext = NULL;
                gen_pi.waitSemaphoreCount = 1;
                gen_pi.pWaitSemaphores = &s->s_gen;
                gen_pi.pImageIndices = &gen_idx;
                gen_pi.pResults = NULL;
                (void)down(queue, &gen_pi);
                t_gen = anf_now_ns();
                generated = 1;
            } else {
                pending[npend++] = s->s_anf;
                pending[npend++] = s->s_acq;
            }
        } else {
            // Not ready: generation is skipped for this frame; S_anf is reaped below.
            pending[npend++] = s->s_anf;
            if (acq == VK_SUCCESS || acq == VK_SUBOPTIMAL_KHR) pending[npend++] = s->s_acq;
        }
    } else {
        // ANF submitted nothing: S_in is reaped below.
        pending[npend++] = s->s_in;
    }

    // d. space the real frame halfway after the generated one, then present it on S_real.
    if (generated && g->smooth_ns > 0) {
        int64_t target = t_gen + g->smooth_ns / 2;
        int64_t sleep_ns = target - anf_now_ns();
        if (sleep_ns > 25000000LL) sleep_ns = 25000000LL;
        if (sleep_ns > 0) {
            struct timespec ts = { (time_t)(sleep_ns / 1000000000LL), (long)(sleep_ns % 1000000000LL) };
            while (nanosleep(&ts, &ts) == EINTR) {}
        }
    }
    VkPresentInfoKHR real_pi = *pi;
    real_pi.waitSemaphoreCount = 1;
    real_pi.pWaitSemaphores = &s->s_real;
    *out_res = down(queue, &real_pi);
    VkPipelineStageFlags reap_stages[2] = { all, all };
    anf_submit(g, queue, NULL, npend, npend ? pending : NULL, reap_stages, 0, NULL, s->fence);
    s->fence_armed = 1;
    if (generated) g->generated++;
    else g->skipped++;
    int64_t pn = anf_now_ns();
    if (g->prev_present_ns) {
        int64_t dt = pn - g->prev_present_ns;
        g->smooth_ns = g->smooth_ns ? (g->smooth_ns * 7 + dt) / 8 : dt;
    }
    g->prev_present_ns = pn;
    anf_log_status(g);
    pthread_mutex_unlock(&g->mu);
    return 1;
}

#else /* DD_UPSCALE_NO_ANDROID: no libanf.so on the glibc PRoot guest */

int wl_anf_fg_enabled(void) {
    const char *v = getenv("DROIDDECK_ANF_FG");
    static int logged;
    if (v && v[0] == '1' && !logged) {
        logged = 1;
        dd_upscale_log(DD_LOG_WARN, "DroidDeckUpscaleANF", "frame generation unavailable in glibc builds");
    }
    return 0;
}

int wl_anf_fg_want_fd_exts(const VkExtensionProperties *avail, uint32_t avail_n) {
    (void)avail; (void)avail_n;
    return 0;
}

AnfFg *wl_anf_fg_device_created(const WlVkDispatch *vk, VkQueue queue, uint32_t queue_family) {
    (void)vk; (void)queue; (void)queue_family;
    return NULL;
}

void wl_anf_fg_device_destroy(AnfFg *g) { (void)g; }

int wl_anf_fg_swapchain_mod(AnfFg *g, const VkSwapchainCreateInfoKHR *in, VkSwapchainCreateInfoKHR *out) {
    (void)g; (void)in; (void)out;
    return 0;
}

void wl_anf_fg_swapchain_created(AnfFg *g, VkSwapchainKHR sc, const VkSwapchainCreateInfoKHR *ci) {
    (void)g; (void)sc; (void)ci;
}

void wl_anf_fg_swapchain_destroy(AnfFg *g, VkSwapchainKHR sc) { (void)g; (void)sc; }

int wl_anf_fg_capture(AnfFg *g, VkCommandBuffer cb, const WlFsr4FrameDesc *frame) {
    (void)g; (void)cb; (void)frame;
    return 0;
}

int wl_anf_fg_present(AnfFg *g, VkQueue queue, const VkPresentInfoKHR *pi,
                      PFN_vkQueuePresentKHR down, VkResult *out_res) {
    (void)g; (void)queue; (void)pi; (void)down; (void)out_res;
    return 0;
}

void wl_anf_fg_forget_image(AnfFg *g, VkImage img) { (void)g; (void)img; }

#endif /* DD_UPSCALE_NO_ANDROID */
