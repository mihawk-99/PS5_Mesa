/*
 * Copyright © 2026 Mihawk
 *
 * SPDX-License-Identifier: MIT
 */

#include "radv_ps5_winsys.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "util/os_time.h"
#include "util/u_atomic.h"
#include "util/u_math.h"

/* A buffer is one direct-memory allocation, mapped for the CPU and the GPU at
 * the same address for as long as it lives, so it is always resident, its GPU
 * address is its CPU address, and mapping it is a view of it (PS5_Vulkan B3). A
 * 32-bit buffer lies in the shaders' address window; any other anywhere below
 * 2^47 (R86-R88). */

uint64_t radv_ps5_allocated_bytes;

/* A buffer freed while the GPU may still run submissions made before the free
 * keeps its memory and its range until they have run, as the amdgpu kernel
 * keeps a freed buffer's pages until its fences signal. Unmapped at once, a
 * read the GPU had still to make faults it (the title is ended), and the range
 * may meanwhile go to another buffer. */
#define RADV_PS5_BO_POOL_MAX_ITEM_BYTES (UINT64_C(1) << 20)
#define RADV_PS5_BO_POOL_MAX_BYTES (UINT64_C(24) << 20)
#define RADV_PS5_BO_POOL_MAX_SLACK_BYTES (UINT64_C(256) << 10)
#define RADV_PS5_BO_POOL_MAX_ENTRIES 256u

struct radv_ps5_retired {
   struct radv_ps5_memory memory;
   uint64_t seq;
   bool sparse;
   bool pool_eligible;
   bool window32;
};

struct radv_ps5_pooled_bo {
   struct radv_ps5_memory memory;
   bool window32;
};

static simple_mtx_t radv_ps5_retired_lock = SIMPLE_MTX_INITIALIZER;
static struct util_dynarray radv_ps5_retired;
static uint32_t radv_ps5_retired_pending;
static struct radv_ps5_pooled_bo radv_ps5_bo_pool[RADV_PS5_BO_POOL_MAX_ENTRIES];
static uint32_t radv_ps5_bo_pool_count;
static uint64_t radv_ps5_bo_pool_bytes;

static void
radv_ps5_memory_release(struct radv_ps5_memory *memory, bool sparse)
{
   if (sparse) {
      radv_ps5_vrange_release(memory);
      return;
   }
   const uint64_t bytes = memory->bytes;
   radv_ps5_memory_free(memory);
   p_atomic_add(&radv_ps5_allocated_bytes, -(int64_t)bytes);
}

static bool
radv_ps5_bo_pool_eligible(const struct radv_ps5_bo *bo)
{
   if (bo->sparse || bo->imported || bo->placed || bo->replayable)
      return false;
   if (bo->flags & (RADEON_FLAG_VIRTUAL | RADEON_FLAG_REPLAYABLE))
      return false;
   if (!bo->memory.cpu || bo->memory.chunks || bo->memory.window_replay)
      return false;
   if (bo->memory.bytes == 0 || bo->memory.bytes > RADV_PS5_BO_POOL_MAX_ITEM_BYTES)
      return false;
   return true;
}

static void
radv_ps5_bo_pool_put_locked(struct radv_ps5_memory *memory, bool window32)
{
   while (radv_ps5_bo_pool_count >= RADV_PS5_BO_POOL_MAX_ENTRIES ||
          radv_ps5_bo_pool_bytes + memory->bytes > RADV_PS5_BO_POOL_MAX_BYTES) {
      if (radv_ps5_bo_pool_count == 0) {
         radv_ps5_memory_release(memory, false);
         return;
      }
      struct radv_ps5_pooled_bo evicted = radv_ps5_bo_pool[0];
      radv_ps5_bo_pool_bytes -= evicted.memory.bytes;
      radv_ps5_bo_pool_count--;
      if (radv_ps5_bo_pool_count > 0) {
         memmove(&radv_ps5_bo_pool[0], &radv_ps5_bo_pool[1],
                 radv_ps5_bo_pool_count * sizeof(radv_ps5_bo_pool[0]));
      }
      radv_ps5_memory_release(&evicted.memory, false);
   }
   radv_ps5_bo_pool[radv_ps5_bo_pool_count++] = (struct radv_ps5_pooled_bo){
      .memory = *memory,
      .window32 = window32,
   };
   radv_ps5_bo_pool_bytes += memory->bytes;
   *memory = (struct radv_ps5_memory){.physical = -1};
}

static bool
radv_ps5_bo_pool_take(uint64_t aligned_size, uint64_t eff_alignment, bool window32, struct radv_ps5_memory *out)
{
   if (aligned_size > RADV_PS5_BO_POOL_MAX_ITEM_BYTES)
      return false;
   simple_mtx_lock(&radv_ps5_retired_lock);
   uint32_t best = UINT32_MAX;
   uint64_t best_bytes = UINT64_MAX;
   for (uint32_t i = 0; i < radv_ps5_bo_pool_count; i++) {
      const struct radv_ps5_pooled_bo *const entry = &radv_ps5_bo_pool[i];
      if (entry->window32 != window32)
         continue;
      if (entry->memory.bytes < aligned_size || entry->memory.bytes >= best_bytes)
         continue;
      if (entry->memory.bytes > aligned_size * 2 ||
          entry->memory.bytes - aligned_size > RADV_PS5_BO_POOL_MAX_SLACK_BYTES)
         continue;
      if (((uint64_t)(uintptr_t)entry->memory.cpu & (eff_alignment - 1)) != 0)
         continue;
      best = i;
      best_bytes = entry->memory.bytes;
      if (best_bytes == aligned_size)
         break;
   }
   if (best == UINT32_MAX) {
      simple_mtx_unlock(&radv_ps5_retired_lock);
      return false;
   }
   *out = radv_ps5_bo_pool[best].memory;
   radv_ps5_bo_pool_bytes -= out->bytes;
   radv_ps5_bo_pool_count--;
   if (best < radv_ps5_bo_pool_count) {
      memmove(&radv_ps5_bo_pool[best], &radv_ps5_bo_pool[best + 1],
              (radv_ps5_bo_pool_count - best) * sizeof(radv_ps5_bo_pool[0]));
   }
   simple_mtx_unlock(&radv_ps5_retired_lock);
   return true;
}

static uint64_t
radv_ps5_bo_pool_purge_locked(void)
{
   const uint64_t freed_bytes = radv_ps5_bo_pool_bytes;
   for (uint32_t i = 0; i < radv_ps5_bo_pool_count; i++)
      radv_ps5_memory_release(&radv_ps5_bo_pool[i].memory, false);
   radv_ps5_bo_pool_count = 0;
   radv_ps5_bo_pool_bytes = 0;
   return freed_bytes;
}

/* Gives back what the GPU has finished with; the newest submission the rest
 * waits for, or 0 if nothing is held. */
static uint64_t
radv_ps5_retired_free_locked(struct radv_ps5_queue *queue, bool allow_pool, bool *freed_any)
{
   const uint64_t completed = radv_ps5_queue_poll(queue);
   uint64_t newest = 0;
   unsigned kept = 0;
   bool freed = false;
   util_dynarray_foreach (&radv_ps5_retired, struct radv_ps5_retired, entry) {
      if (entry->seq <= completed) {
         if (allow_pool && entry->pool_eligible)
            radv_ps5_bo_pool_put_locked(&entry->memory, entry->window32);
         else
            radv_ps5_memory_release(&entry->memory, entry->sparse);
         freed = true;
      } else {
         newest = MAX2(newest, entry->seq);
         *util_dynarray_element(&radv_ps5_retired, struct radv_ps5_retired, kept++) = *entry;
      }
   }
   radv_ps5_retired.size = kept * sizeof(struct radv_ps5_retired);
   if (freed_any)
      *freed_any = freed;
   return newest;
}

void
radv_ps5_bo_reap(struct radv_ps5_queue *queue)
{
   if (!queue || p_atomic_read(&radv_ps5_retired_pending) == 0)
      return;
   simple_mtx_lock(&radv_ps5_retired_lock);
   bool freed = false;
   (void)radv_ps5_retired_free_locked(queue, true, &freed);
   p_atomic_set(&radv_ps5_retired_pending, util_dynarray_num_elements(&radv_ps5_retired, struct radv_ps5_retired));
   simple_mtx_unlock(&radv_ps5_retired_lock);
}

static void
radv_ps5_memory_retire(struct radv_ps5_queue *queue, struct radv_ps5_memory *memory, bool sparse,
                       bool pool_eligible, bool window32)
{
   const uint64_t seq = p_atomic_read(&queue->submitted_seq);
   if (seq <= radv_ps5_queue_poll(queue)) {
      if (pool_eligible) {
         simple_mtx_lock(&radv_ps5_retired_lock);
         radv_ps5_bo_pool_put_locked(memory, window32);
         bool freed = false;
         (void)radv_ps5_retired_free_locked(queue, true, &freed);
         p_atomic_set(&radv_ps5_retired_pending, util_dynarray_num_elements(&radv_ps5_retired, struct radv_ps5_retired));
         simple_mtx_unlock(&radv_ps5_retired_lock);
         return;
      }
      radv_ps5_memory_release(memory, sparse);
      radv_ps5_bo_reap(queue);
      return;
   }
   simple_mtx_lock(&radv_ps5_retired_lock);
   struct radv_ps5_retired *const slot = util_dynarray_grow(&radv_ps5_retired, struct radv_ps5_retired, 1);
   if (slot) {
      *slot = (struct radv_ps5_retired){
         .memory = *memory,
         .seq = seq,
         .sparse = sparse,
         .pool_eligible = pool_eligible,
         .window32 = window32,
      };
      bool freed = false;
      (void)radv_ps5_retired_free_locked(queue, true, &freed);
      p_atomic_set(&radv_ps5_retired_pending, util_dynarray_num_elements(&radv_ps5_retired, struct radv_ps5_retired));
      simple_mtx_unlock(&radv_ps5_retired_lock);
   } else {
      simple_mtx_unlock(&radv_ps5_retired_lock);
      radv_ps5_queue_wait_seq(queue, seq, OS_TIMEOUT_INFINITE);
      radv_ps5_memory_release(memory, sparse);
   }
}

/* After an allocation failed: purges pooled small BOs, waits for the GPU to
 * finish with any in-flight retired memory and gives it back; false if nothing
 * was held. */
static bool
radv_ps5_retired_wait(struct radv_ps5_queue *queue)
{
   simple_mtx_lock(&radv_ps5_retired_lock);
   bool freed = radv_ps5_bo_pool_purge_locked() > 0;
   bool retired_freed = false;
   const uint64_t newest = radv_ps5_retired_free_locked(queue, false, &retired_freed);
   freed |= retired_freed;
   p_atomic_set(&radv_ps5_retired_pending, util_dynarray_num_elements(&radv_ps5_retired, struct radv_ps5_retired));
   simple_mtx_unlock(&radv_ps5_retired_lock);

   if (newest && radv_ps5_queue_wait_seq(queue, newest, OS_TIMEOUT_INFINITE)) {
      simple_mtx_lock(&radv_ps5_retired_lock);
      bool more = false;
      (void)radv_ps5_retired_free_locked(queue, false, &more);
      freed |= more | (radv_ps5_bo_pool_purge_locked() > 0);
      p_atomic_set(&radv_ps5_retired_pending, util_dynarray_num_elements(&radv_ps5_retired, struct radv_ps5_retired));
      simple_mtx_unlock(&radv_ps5_retired_lock);
   }
   return freed;
}

/* Memory reports (VK_EXT_device_memory_report) name a buffer by an id that is
 * never 0 and never reused. */
static uint64_t radv_ps5_next_obj_id;

static VkResult
radv_ps5_buffer_create(struct radeon_winsys *rws, uint64_t size, unsigned alignment, enum radeon_bo_domain domain,
                       enum radeon_bo_flag flags, unsigned priority, uint64_t replay_address,
                       struct radeon_winsys_bo **out_bo)
{
   (void)priority;
   struct radv_ps5_winsys *const ws = radv_ps5_winsys(rws);
   *out_bo = NULL;

   /* A sparse resource: a range with nothing bound yet (radv_ps5_vrange_*),
    * placed for capture and replay as any other buffer is. */
   if (flags & RADEON_FLAG_VIRTUAL) {
      struct radv_ps5_bo *const bo = calloc(1, sizeof(*bo));
      if (!bo)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      bool reserved;
      do {
         reserved = radv_ps5_vrange_reserve(size, flags & RADEON_FLAG_32BIT,
                                            (flags & RADEON_FLAG_REPLAYABLE) || replay_address, replay_address,
                                            &bo->memory);
      } while (!reserved && radv_ps5_retired_wait(ws->queue));
      if (!reserved) {
         free(bo);
         return replay_address ? VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS : VK_ERROR_OUT_OF_DEVICE_MEMORY;
      }
      bo->ws = ws;
      bo->flags = flags;
      bo->sparse = true;
      bo->base.is_virtual = true;
      bo->base.va = (uint64_t)(uintptr_t)bo->memory.cpu;
      bo->base.size = size;
      bo->base.is_local = true;
      bo->base.use_global_list = true;
      bo->base.initial_domain = domain;
      bo->base.obj_id = p_atomic_inc_return(&radv_ps5_next_obj_id);
      *out_bo = &bo->base;
      return VK_SUCCESS;
   }
   /* Capture and replay: a captured buffer outside the window goes at the top
    * of the device-memory region, and a replayed one at its captured address
    * or nowhere (radv_ps5_memory_alloc_replayable). */
   if (size > UINT64_MAX - RADV_PS5_PAGE_BYTES)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   const bool window32 = flags & RADEON_FLAG_32BIT;
   const bool replayable = (flags & RADEON_FLAG_REPLAYABLE) || replay_address;
   const uint64_t aligned_size = align64(MAX2(size, 1), RADV_PS5_PAGE_BYTES);
   const uint64_t eff_alignment = util_next_power_of_two64(MAX2((uint64_t)alignment, RADV_PS5_PAGE_BYTES));

   struct radv_ps5_bo *const bo = calloc(1, sizeof(*bo));
   if (!bo)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   bool allocated = false;
   bool from_pool = false;
   if (!replayable && aligned_size <= RADV_PS5_BO_POOL_MAX_ITEM_BYTES) {
      radv_ps5_bo_reap(ws->queue);
      allocated = radv_ps5_bo_pool_take(aligned_size, eff_alignment, window32, &bo->memory);
      from_pool = allocated;
   }
   if (!allocated) {
      radv_ps5_bo_reap(ws->queue);
      do {
         allocated = replayable ? radv_ps5_memory_alloc_replayable(size, alignment, window32, replay_address, &bo->memory)
                                : radv_ps5_memory_alloc(size, alignment, window32, &bo->memory);
      } while (!allocated && radv_ps5_retired_wait(ws->queue));
   }
   if (!allocated) {
      free(bo);
      return replay_address ? VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS : VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }
   bo->ws = ws;
   bo->flags = flags;
   bo->replayable = replayable;
   bo->base.va = (uint64_t)(uintptr_t)bo->memory.cpu;
   bo->base.size = size;
   bo->base.is_local = true;
   bo->base.use_global_list = true;
   bo->base.initial_domain = domain;
   bo->base.obj_id = p_atomic_inc_return(&radv_ps5_next_obj_id);

   /* Direct memory arrives with whatever the pool held. amdgpu gives GTT
    * buffers zeroed pages and VRAM ones zeroes when asked, and RADV relies on
    * both: an event's buffer is never written before its first status read
    * (dEQP-VK.api.command_buffers.submit_count_equal_zero read a stale 1).
    * The GPU reads through the CPU's writes only once they are in memory. */
   if ((flags & RADEON_FLAG_ZERO_VRAM) || (domain & RADEON_DOMAIN_GTT)) {
      memset(bo->memory.cpu, 0, size);
      radv_ps5_cpu_flush(bo->memory.cpu, size);
   }

   if (!from_pool)
      p_atomic_add(&radv_ps5_allocated_bytes, bo->memory.bytes);
   if (domain & RADEON_DOMAIN_VRAM)
      p_atomic_add(&ws->allocated_vram, bo->memory.bytes);
   else
      p_atomic_add(&ws->allocated_gtt, bo->memory.bytes);

   *out_bo = &bo->base;
   return VK_SUCCESS;
}

static void
radv_ps5_buffer_destroy(struct radeon_winsys *rws, struct radeon_winsys_bo *base)
{
   struct radv_ps5_winsys *const ws = radv_ps5_winsys(rws);
   struct radv_ps5_bo *const bo = radv_ps5_bo(base);
   if (!bo)
      return;
   if (bo->sparse) {
      radv_ps5_memory_retire(ws->queue, &bo->memory, true, false, false);
      free(bo);
      return;
   }
   /* The application's memory stays its own. */
   if (bo->imported) {
      free(bo);
      return;
   }
   if (bo->base.initial_domain & RADEON_DOMAIN_VRAM)
      p_atomic_add(&ws->allocated_vram, -(int64_t)bo->memory.bytes);
   else
      p_atomic_add(&ws->allocated_gtt, -(int64_t)bo->memory.bytes);
   const bool pool_eligible = radv_ps5_bo_pool_eligible(bo);
   const bool window32 = (bo->flags & RADEON_FLAG_32BIT) != 0;
   if (bo->placed)
      radv_ps5_memory_unmap_at(bo->placed, bo->memory.bytes, false);
   radv_ps5_memory_retire(ws->queue, &bo->memory, false, pool_eligible, window32);
   free(bo);
}

static void *
radv_ps5_buffer_map(struct radeon_winsys *rws, struct radeon_winsys_bo *base, bool use_fixed_addr, void *fixed_addr)
{
   (void)rws;
   struct radv_ps5_bo *const bo = radv_ps5_bo(base);
   if (bo->sparse)
      return NULL;
   if (!use_fixed_addr)
      return bo->memory.cpu;

   /* A placed mapping (VK_EXT_map_memory_placed): the same direct memory mapped
    * again for the CPU, at the address the application chose. The GPU keeps
    * the first mapping's address. */
   if (bo->placed || !radv_ps5_memory_map_at(&bo->memory, fixed_addr))
      return NULL;
   bo->placed = fixed_addr;
   return fixed_addr;
}

static void
radv_ps5_buffer_unmap(struct radeon_winsys *rws, struct radeon_winsys_bo *base, bool replace)
{
   (void)rws;
   struct radv_ps5_bo *const bo = radv_ps5_bo(base);
   /* The first mapping lasts as long as the buffer; only a placed one goes. */
   if (!bo->placed)
      return;
   radv_ps5_memory_unmap_at(bo->placed, bo->memory.bytes, replace);
   bo->placed = NULL;
}

static void
radv_ps5_buffer_flush_cpu(struct radeon_winsys *rws, struct radeon_winsys_bo *base, uint64_t offset, uint64_t size)
{
   (void)rws;
   if (!base)
      return;
   struct radv_ps5_bo *const bo = radv_ps5_bo(base);
   if (bo->sparse || !bo->memory.cpu || offset >= bo->memory.bytes)
      return;
   const uint64_t clamped = MIN2(size, bo->memory.bytes - offset);
   if (clamped)
      radv_ps5_cpu_flush((const uint8_t *)bo->memory.cpu + offset, clamped);
}

static VkResult
radv_ps5_buffer_from_ptr(struct radeon_winsys *rws, void *pointer, uint64_t size, unsigned priority,
                         struct radeon_winsys_bo **out_bo)
{
   (void)priority;
   struct radv_ps5_winsys *const ws = radv_ps5_winsys(rws);
   *out_bo = NULL;

   /* Host memory the application owns, at the address the CPU uses, once it
    * has GPU access. */
   const uint64_t va = (uint64_t)(uintptr_t)pointer;
   if (!size || va % RADV_PS5_PAGE_BYTES || size % RADV_PS5_PAGE_BYTES || va >= RADV_PS5_GPU_ADDRESS_LIMIT ||
       size > RADV_PS5_GPU_ADDRESS_LIMIT - va || !radv_ps5_memory_grant_gpu(pointer, size))
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;

   struct radv_ps5_bo *const bo = calloc(1, sizeof(*bo));
   if (!bo)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   bo->ws = ws;
   bo->imported = true;
   bo->memory = (struct radv_ps5_memory){.cpu = pointer, .bytes = size, .physical = -1};
   bo->base.va = va;
   bo->base.size = size;
   bo->base.is_local = false;
   bo->base.use_global_list = true;
   bo->base.initial_domain = RADEON_DOMAIN_GTT;
   bo->base.obj_id = p_atomic_inc_return(&radv_ps5_next_obj_id);
   *out_bo = &bo->base;
   return VK_SUCCESS;
}

static VkResult
radv_ps5_buffer_from_fd(struct radeon_winsys *rws, int fd, unsigned priority, struct radeon_winsys_bo **out_bo,
                        uint64_t *alloc_size)
{
   (void)rws;
   (void)fd;
   (void)priority;
   (void)alloc_size;
   *out_bo = NULL;
   return VK_ERROR_INVALID_EXTERNAL_HANDLE;
}

static bool
radv_ps5_buffer_get_fd(struct radeon_winsys *rws, struct radeon_winsys_bo *bo, int *fd)
{
   (void)rws;
   (void)bo;
   (void)fd;
   return false;
}

static bool
radv_ps5_buffer_get_flags_from_fd(struct radeon_winsys *rws, int fd, enum radeon_bo_domain *domains,
                                  enum radeon_bo_flag *flags)
{
   (void)rws;
   (void)fd;
   (void)domains;
   (void)flags;
   return false;
}

static void
radv_ps5_buffer_set_metadata(struct radeon_winsys *rws, struct radeon_winsys_bo *base, struct radeon_bo_metadata *md)
{
   (void)rws;
   radv_ps5_bo(base)->metadata = *md;
}

static void
radv_ps5_buffer_get_metadata(struct radeon_winsys *rws, struct radeon_winsys_bo *base, struct radeon_bo_metadata *md)
{
   (void)rws;
   *md = radv_ps5_bo(base)->metadata;
}

static VkResult
radv_ps5_buffer_virtual_bind(struct radeon_winsys *rws, struct radeon_winsys_bo *parent, uint64_t offset,
                             uint64_t size, struct radeon_winsys_bo *bo, uint64_t bo_offset)
{
   (void)rws;
   struct radv_ps5_bo *const range = radv_ps5_bo(parent);
   if (!range->sparse || offset > range->memory.bytes || size > range->memory.bytes - offset)
      return VK_ERROR_UNKNOWN;
   uint8_t *const at = (uint8_t *)range->memory.cpu + offset;
   const bool done = bo ? radv_ps5_vrange_bind(at, size, &radv_ps5_bo(bo)->memory, bo_offset)
                        : radv_ps5_vrange_unbind(at, size);
   if (!done)
      fprintf(stderr, "radv/ps5: sparse %s of %" PRIu64 " bytes at %p failed\n", bo ? "bind" : "unbind", size,
              (void *)at);
   return done ? VK_SUCCESS : VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

static VkResult
radv_ps5_buffer_make_resident(struct radeon_winsys *rws, struct radeon_winsys_bo *bo, bool resident)
{
   (void)rws;
   (void)bo;
   (void)resident;
   return VK_SUCCESS;
}

static bool
radv_ps5_bo_wait_for_idle(struct radeon_winsys *rws, struct radeon_winsys_bo *bo)
{
   (void)bo;
   struct radv_ps5_queue *const queue = radv_ps5_winsys(rws)->queue;
   return radv_ps5_queue_wait_seq(queue, p_atomic_read(&queue->submitted_seq), OS_TIMEOUT_INFINITE);
}

static void
radv_ps5_dump_bo_ranges(struct radeon_winsys *rws, FILE *file)
{
   (void)rws;
   (void)file;
}

static void
radv_ps5_dump_bo_log(struct radeon_winsys *rws, FILE *file)
{
   (void)rws;
   (void)file;
}

void
radv_ps5_bo_init_functions(struct radv_ps5_winsys *ws)
{
   ws->base.buffer_create = radv_ps5_buffer_create;
   ws->base.buffer_destroy = radv_ps5_buffer_destroy;
   ws->base.buffer_map = radv_ps5_buffer_map;
   ws->base.buffer_unmap = radv_ps5_buffer_unmap;
   ws->base.buffer_flush_cpu = radv_ps5_buffer_flush_cpu;
   ws->base.buffer_from_ptr = radv_ps5_buffer_from_ptr;
   ws->base.buffer_from_fd = radv_ps5_buffer_from_fd;
   ws->base.buffer_get_fd = radv_ps5_buffer_get_fd;
   ws->base.buffer_get_flags_from_fd = radv_ps5_buffer_get_flags_from_fd;
   ws->base.buffer_set_metadata = radv_ps5_buffer_set_metadata;
   ws->base.buffer_get_metadata = radv_ps5_buffer_get_metadata;
   ws->base.buffer_virtual_bind = radv_ps5_buffer_virtual_bind;
   ws->base.buffer_make_resident = radv_ps5_buffer_make_resident;
   ws->base.bo_wait_for_idle = radv_ps5_bo_wait_for_idle;
   ws->base.dump_bo_ranges = radv_ps5_dump_bo_ranges;
   ws->base.dump_bo_log = radv_ps5_dump_bo_log;
}
