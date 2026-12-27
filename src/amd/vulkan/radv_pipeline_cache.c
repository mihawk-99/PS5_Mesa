/*
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#include "radv_pipeline_cache.h"
#include <stdio.h>
#include "util/macros.h"
#include "util/mesa-blake3.h"
#include "util/u_atomic.h"
#include "nir.h"
#include "nir_serialize.h"
#include "radv_descriptor_set.h"
#include "radv_device.h"
#include "radv_instance.h"
#include "radv_physical_device.h"
#include "radv_pipeline.h"
#include "radv_pipeline_binary.h"
#include "radv_pipeline_compute.h"
#include "radv_pipeline_graphics.h"
#include "radv_gs_compute.h"
#include "radv_pipeline_rt.h"
#include "radv_shader.h"
#include "vk_alloc.h"
#include "vk_pipeline.h"

#include "aco_interface.h"

void
radv_hash_graphics_spirv_to_nir(blake3_hash hash, const struct radv_shader_stage *stage,
                                const struct radv_spirv_to_nir_options *options)
{
   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, &stage->key, sizeof(stage->key));
   _mesa_blake3_update(&ctx, options, sizeof(*options));
   _mesa_blake3_update(&ctx, stage->shader_blake3, sizeof(stage->shader_blake3));
   _mesa_blake3_final(&ctx, hash);
}

static void
radv_shader_destroy(struct vk_device *_device, struct vk_pipeline_cache_object *object)
{
   struct radv_device *device = container_of(_device, struct radv_device, vk);
   struct radv_shader *shader = container_of(object, struct radv_shader, base);

   if (device->shader_use_invisible_vram) {
      /* Wait for any pending upload to complete, or we'll be writing into freed shader memory. */
      radv_shader_wait_for_upload(device, shader->upload_seq);
   }

   radv_free_shader_memory(device, shader->alloc);

   free(shader->code);
   free(shader->dbg.spirv);
   free(shader->dbg.nir_string);
   free(shader->dbg.disasm_string);
   free(shader->dbg.ir_string);
   free(shader->dbg.args_string);
   free(shader->dbg.statistics);
   free(shader->dbg.debug_info);

   vk_pipeline_cache_object_finish(&shader->base);
   free(shader);
}

struct radv_shader *
radv_shader_deserialize(struct radv_device *device, const void *key_data, size_t key_size, struct blob_reader *blob)
{
   const struct radv_shader_binary *binary = blob_read_bytes(blob, sizeof(struct radv_shader_binary));

   struct radv_shader *shader;
   radv_shader_create_uncached(device, binary, false, NULL, NULL, &shader);
   if (!shader)
      return NULL;

   radv_parse_binary_debug_info(&device->compiler_info, binary, &shader->dbg);

   assert(key_size == sizeof(shader->hash));
   memcpy(shader->hash, key_data, key_size);
   blob_skip_bytes(blob, binary->total_size - sizeof(struct radv_shader_binary));

   /* serialize_binary() has a fast path for when this debug information doesn't exist. */
   if (blob->current != blob->end) {
      shader->dbg.spirv_size = blob_read_uint32(blob);
      shader->dbg.spirv = malloc(shader->dbg.spirv_size);
      blob_copy_bytes(blob, shader->dbg.spirv, shader->dbg.spirv_size);

      const char *nir_string = blob_read_string(blob);
      const char *args_string = blob_read_string(blob);
      shader->dbg.nir_string = (nir_string && nir_string[0]) ? strdup(nir_string) : NULL;
      shader->dbg.args_string = (args_string && args_string[0]) ? strdup(args_string) : NULL;
   }

   return shader;
}

static struct vk_pipeline_cache_object *
radv_shader_cache_deserialize(struct vk_pipeline_cache *cache, const void *key_data, size_t key_size,
                              struct blob_reader *blob)
{
   struct radv_device *device = container_of(cache->base.device, struct radv_device, vk);
   struct radv_shader *shader;

   shader = radv_shader_deserialize(device, key_data, key_size, blob);

   return shader ? &shader->base : NULL;
}

static void
serialize_shader_debug_info(struct blob *blob, const struct radv_shader_debug_info *dbg)
{
   blob_write_uint32(blob, dbg->spirv_size);
   blob_write_bytes(blob, dbg->spirv, dbg->spirv_size);
   blob_write_string(blob, dbg->nir_string ? dbg->nir_string : "");
   blob_write_string(blob, dbg->args_string ? dbg->args_string : "");
}

static void
serialize_binary(struct blob *blob, const struct radv_shader_binary *binary, const struct radv_shader_debug_info *dbg)
{
   if (dbg && (dbg->spirv_size || dbg->nir_string || dbg->args_string)) {
      blob_init(blob);
      blob_write_bytes(blob, binary, binary->total_size);
      serialize_shader_debug_info(blob, dbg);
      free(dbg->spirv);
      free(dbg->nir_string);
      free(dbg->args_string);
   } else {
      blob_init_fixed(blob, (void *)binary, binary->total_size);
      blob_reserve_bytes(blob, binary->total_size);
   }
}

void
radv_shader_serialize(struct radv_shader *shader, struct blob *blob)
{
   size_t stats_size = shader->dbg.statistics ? sizeof(struct amd_stats) : 0;
   size_t ir_size = shader->dbg.ir_string ? strlen(shader->dbg.ir_string) + 1 : 0;
   size_t disasm_size = shader->dbg.disasm_string ? strlen(shader->dbg.disasm_string) + 1 : 0;
   size_t debug_info_size = shader->dbg.debug_info_count * sizeof(struct ac_shader_debug_info);
   size_t code_size = shader->code_size;
   uint32_t total_size =
      sizeof(struct radv_shader_binary_legacy) + code_size + stats_size + ir_size + disasm_size + debug_info_size;

   struct radv_shader_binary_legacy binary = {
      .base =
         {
            .type = RADV_BINARY_TYPE_LEGACY,
            .config = shader->config,
            .info = shader->info,
            .total_size = total_size,
         },
      .code_size = code_size,
      .exec_size = shader->exec_size,
      .ir_size = ir_size,
      .disasm_size = disasm_size,
      .stats_size = stats_size,
      .debug_info_size = debug_info_size,
   };

   blob_write_bytes(blob, &binary, sizeof(struct radv_shader_binary_legacy));
   blob_write_bytes(blob, shader->dbg.statistics, stats_size);
   blob_write_bytes(blob, shader->code, code_size);
   blob_write_bytes(blob, shader->dbg.ir_string, binary.ir_size);
   blob_write_bytes(blob, shader->dbg.disasm_string, binary.disasm_size);
   blob_write_bytes(blob, shader->dbg.debug_info, binary.debug_info_size);

   if (shader->dbg.spirv_size || shader->dbg.nir_string || shader->dbg.args_string)
      serialize_shader_debug_info(blob, &shader->dbg);
}

static bool
radv_shader_cache_serialize(struct vk_pipeline_cache_object *object, struct blob *blob)
{
   struct radv_shader *shader = container_of(object, struct radv_shader, base);

   radv_shader_serialize(shader, blob);
   return true;
}

static bool
radv_is_cache_disabled(const struct radv_compiler_info *compiler_info, const struct vk_pipeline_cache *cache)
{
   if (compiler_info->cache_disabled)
      return true;

   if (!cache) {
      /* When the application doesn't provide a pipeline cache and the in-memory cache is also
       * disabled.
       */
      cache = compiler_info->mem_cache;
      if (!cache)
         return true;
   }

   return false;
}

struct radv_shader *
radv_shader_create(struct radv_device *device, struct vk_pipeline_cache *cache, const struct radv_shader_binary *binary,
                   bool skip_cache, struct radv_shader_debug_info *dbg)
{
   if (radv_is_cache_disabled(&device->compiler_info, cache) || skip_cache || (dbg && dbg->dump_shader)) {
      struct radv_shader *shader;
      radv_shader_create_uncached(device, binary, false, NULL, dbg, &shader);
      /* radv_parse_binary_debug_info() might have been done earlier by radv_shader_dump_asm(). Skip it in that case to
       * avoid memory leaks. */
      if (!dbg || (!dbg->statistics && !dbg->ir_string && !dbg->disasm_string && !dbg->debug_info_count))
         radv_parse_binary_debug_info(&device->compiler_info, binary, &shader->dbg);
      return shader;
   }

   if (!cache)
      cache = device->mem_cache;

   blake3_hash hash;
   _mesa_blake3_compute(binary, binary->total_size, hash);

   struct blob blob;
   serialize_binary(&blob, binary, dbg);

   struct vk_pipeline_cache_object *shader_obj;
   shader_obj =
      vk_pipeline_cache_create_and_insert_object(cache, hash, sizeof(hash), blob.data, blob.size, &radv_shader_ops);

   blob_finish(&blob);

   return shader_obj ? container_of(shader_obj, struct radv_shader, base) : NULL;
}

const struct vk_pipeline_cache_object_ops radv_shader_ops = {
   .serialize = radv_shader_cache_serialize,
   .deserialize = radv_shader_cache_deserialize,
   .destroy = radv_shader_destroy,
};

struct radv_pipeline_cache_object {
   struct vk_pipeline_cache_object base;
   unsigned num_shaders;
   uint32_t data_size;
   void *data; /* Generic data stored alongside the shaders */
   uint8_t blake3[BLAKE3_KEY_LEN];
   struct radv_shader *shaders[];
};

const struct vk_pipeline_cache_object_ops radv_pipeline_ops;

static struct radv_pipeline_cache_object *
radv_pipeline_cache_object_create(struct vk_device *device, unsigned num_shaders, const void *hash, unsigned data_size)
{
   const size_t size =
      sizeof(struct radv_pipeline_cache_object) + (num_shaders * sizeof(struct radv_shader *)) + data_size;

   struct radv_pipeline_cache_object *object = vk_alloc(&device->alloc, size, 8, VK_SYSTEM_ALLOCATION_SCOPE_CACHE);
   if (!object)
      return NULL;

   vk_pipeline_cache_object_init(device, &object->base, &radv_pipeline_ops, object->blake3, BLAKE3_KEY_LEN);
   object->num_shaders = num_shaders;
   object->data = &object->shaders[num_shaders];
   object->data_size = data_size;
   memcpy(object->blake3, hash, BLAKE3_KEY_LEN);
   memset(object->shaders, 0, sizeof(object->shaders[0]) * num_shaders);
   memset(object->data, 0, data_size);

   return object;
}

static void
radv_pipeline_cache_object_destroy(struct vk_device *_device, struct vk_pipeline_cache_object *object)
{
   struct radv_device *device = container_of(_device, struct radv_device, vk);
   struct radv_pipeline_cache_object *pipeline_obj = container_of(object, struct radv_pipeline_cache_object, base);

   for (unsigned i = 0; i < pipeline_obj->num_shaders; i++) {
      if (pipeline_obj->shaders[i])
         radv_shader_unref(device, pipeline_obj->shaders[i]);
   }

   vk_pipeline_cache_object_finish(&pipeline_obj->base);
   vk_free(&_device->alloc, pipeline_obj);
}

static struct vk_pipeline_cache_object *
radv_pipeline_cache_object_deserialize(struct vk_pipeline_cache *cache, const void *key_data, size_t key_size,
                                       struct blob_reader *blob)
{
   struct radv_device *device = container_of(cache->base.device, struct radv_device, vk);
   assert(key_size == BLAKE3_KEY_LEN);
   unsigned total_size = blob->end - blob->current;
   unsigned num_shaders = blob_read_uint32(blob);
   if (num_shaders == 0) {
      fprintf(stderr, "radv/ps5: a cached pipeline object has no shader (written by an earlier run); "
                      "dropped, the pipeline is compiled again\n");
      return NULL;
   }
   unsigned data_size = blob_read_uint32(blob);

   struct radv_pipeline_cache_object *object;
   object = radv_pipeline_cache_object_create(&device->vk, num_shaders, key_data, data_size);
   if (!object)
      return NULL;

   object->base.data_size = total_size;

   for (unsigned i = 0; i < num_shaders; i++) {
      const uint8_t *hash = blob_read_bytes(blob, sizeof(blake3_hash));
      struct vk_pipeline_cache_object *shader =
         vk_pipeline_cache_lookup_object(cache, hash, sizeof(blake3_hash), &radv_shader_ops, NULL);

      if (!shader) {
         /* If some shader could not be created from cache, better return NULL here than having
          * an incomplete cache object which needs to be fixed up later.
          */
         vk_pipeline_cache_object_unref(&device->vk, &object->base);
         return NULL;
      }

      object->shaders[i] = container_of(shader, struct radv_shader, base);
   }

   blob_copy_bytes(blob, object->data, data_size);

   return &object->base;
}

static bool
radv_pipeline_cache_object_serialize(struct vk_pipeline_cache_object *object, struct blob *blob)
{
   struct radv_pipeline_cache_object *pipeline_obj = container_of(object, struct radv_pipeline_cache_object, base);

   blob_write_uint32(blob, pipeline_obj->num_shaders);
   blob_write_uint32(blob, pipeline_obj->data_size);

   for (unsigned i = 0; i < pipeline_obj->num_shaders; i++)
      blob_write_bytes(blob, pipeline_obj->shaders[i]->hash, sizeof(pipeline_obj->shaders[i]->hash));

   blob_write_bytes(blob, pipeline_obj->data, pipeline_obj->data_size);

   return true;
}

const struct vk_pipeline_cache_object_ops radv_pipeline_ops = {
   .serialize = radv_pipeline_cache_object_serialize,
   .deserialize = radv_pipeline_cache_object_deserialize,
   .destroy = radv_pipeline_cache_object_destroy,
};

static void
radv_report_pso_cache_stats(struct radv_device *device, const struct radv_pipeline *pipeline, bool cache_hit)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radv_instance *instance = radv_physical_device_instance(pdev);

   if (!(instance->debug_flags & RADV_DEBUG_PSO_CACHE_STATS))
      return;

   /* Only gather PSO cache stats for application pipelines. */
   if (pipeline->is_internal)
      return;

   assert(pipeline->type < ARRAY_SIZE(device->pso_cache_stats));

   simple_mtx_lock(&device->pso_cache_stats_mtx);

   if (cache_hit) {
      device->pso_cache_stats[pipeline->type].hits++;
   } else {
      device->pso_cache_stats[pipeline->type].misses++;
   }

   fprintf(
      stderr,
      "radv: PSO cache stats: gfx (hits=%d, misses=%d), gfx_lib (hits=%d, misses=%d), compute (hits=%d, misses=%d), rt "
      "(hits=%d, misses=%d)\n",
      device->pso_cache_stats[RADV_PIPELINE_GRAPHICS].hits, device->pso_cache_stats[RADV_PIPELINE_GRAPHICS].misses,
      device->pso_cache_stats[RADV_PIPELINE_GRAPHICS_LIB].hits,
      device->pso_cache_stats[RADV_PIPELINE_GRAPHICS_LIB].misses, device->pso_cache_stats[RADV_PIPELINE_COMPUTE].hits,
      device->pso_cache_stats[RADV_PIPELINE_COMPUTE].misses, device->pso_cache_stats[RADV_PIPELINE_RAY_TRACING].hits,
      device->pso_cache_stats[RADV_PIPELINE_RAY_TRACING].misses);

   simple_mtx_unlock(&device->pso_cache_stats_mtx);
}

static struct radv_pipeline_cache_object *
radv_pipeline_cache_object_search(struct radv_device *device, struct vk_pipeline_cache *cache,
                                  const struct radv_pipeline *pipeline, bool *found_in_application_cache)
{
   *found_in_application_cache = false;

   if (radv_is_cache_disabled(&device->compiler_info, cache))
      return NULL;

   bool *found = found_in_application_cache;
   if (!cache) {
      cache = device->mem_cache;
      found = NULL;
   }

   struct vk_pipeline_cache_object *object =
      vk_pipeline_cache_lookup_object(cache, pipeline->blake3, BLAKE3_KEY_LEN, &radv_pipeline_ops, found);

   radv_report_pso_cache_stats(device, pipeline, !!object);

   if (!object)
      return NULL;

   return container_of(object, struct radv_pipeline_cache_object, base);
}

/* Compute GS has a rasterization VS and several independent CS passes.
 * Keep all of them as normal shader cache objects. Dynamic vertex input
 * also needs the pre-fetch NIR to compile variants for future draws.
 * Never persist a pipeline layout, mutex or live vertex variants. */
struct radv_gs_cache_data {
   struct poly_gs_info info;
   struct radv_gs_compute_tess_info tess;
   uint64_t vs_outputs;
   struct radv_shader_stage_key vs_key;
   uint32_t mask;
   uint32_t nir_size;
};

static bool
radv_restore_gs_compute(struct radv_device *device, struct radv_graphics_pipeline *pipeline,
                        const struct radv_graphics_pipeline_state *gfx_state,
                        const struct radv_pipeline_cache_object *obj)
{
   const struct radv_gs_cache_data *data = obj->data;
   if (obj->data_size < sizeof(*data) || obj->data_size - sizeof(*data) != data->nir_size)
      return false;

   struct radv_shader *passes[RADV_GS_COMPUTE_SHADERS] = {NULL};
   uint32_t mask = 0;
   for (unsigned i = 0; i < obj->num_shaders; ++i) {
      struct radv_shader *shader = obj->shaders[i];
      if (shader->info.stage != MESA_SHADER_COMPUTE)
         continue;
      const unsigned index = radv_gs_compute_index(shader->info.gs_compute);
      if (index >= RADV_GS_COMPUTE_SHADERS || passes[index])
         return false;
      passes[index] = shader;
      mask |= BITFIELD_BIT(index);
   }

   if (mask != data->mask || !passes[radv_gs_compute_index(RADV_GS_COMPUTE_MAIN)] ||
       !!passes[radv_gs_compute_index(RADV_GS_COMPUTE_VS)] == !!data->nir_size ||
       !!passes[radv_gs_compute_index(RADV_GS_COMPUTE_TCS)] != data->tess.used ||
       !!passes[radv_gs_compute_index(RADV_GS_COMPUTE_TES)] != data->tess.used)
      return false;

   struct radv_gs_compute_pipeline *gs = calloc(1, sizeof(*gs));
   if (!gs)
      return false;

   if (data->nir_size) {
      const struct radv_gs_compute_binaries binaries = {
         .vs_nir = (void *)(data + 1),
         .vs_nir_size = data->nir_size,
         .vs_key = data->vs_key,
      };
      gs->deferred_vs =
         radv_gs_compute_deferred_vs_create(device, &binaries, &gfx_state->layout, &gfx_state->key.gfx_state);
      if (!gs->deferred_vs) {
         free(gs);
         return false;
      }
   }

   gs->info = data->info;
   gs->tess = data->tess;
   gs->vs_outputs = data->vs_outputs;
   for (unsigned i = 0; i < RADV_GS_COMPUTE_SHADERS; ++i) {
      if (passes[i])
         gs->shaders[i] = radv_shader_ref(passes[i]);
   }
   pipeline->base.gs_compute = gs;
   return true;
}

bool
radv_graphics_pipeline_cache_search(struct radv_device *device, struct vk_pipeline_cache *cache,
                                    struct radv_graphics_pipeline *pipeline,
                                    const struct radv_graphics_pipeline_state *gfx_state,
                                    bool *found_in_application_cache)
{
   struct radv_pipeline_cache_object *pipeline_obj;

   pipeline_obj = radv_pipeline_cache_object_search(device, cache, &pipeline->base, found_in_application_cache);
   if (!pipeline_obj)
      return false;

   for (unsigned i = 0; i < pipeline_obj->num_shaders; i++) {
      mesa_shader_stage s = pipeline_obj->shaders[i]->info.stage;
      if (s == MESA_SHADER_COMPUTE)
         continue;
      if (s == MESA_SHADER_VERTEX && i > 0) {
         /* The GS copy-shader is a VS placed after all other stages */
         assert(i == pipeline_obj->num_shaders - 1 && pipeline->base.shaders[MESA_SHADER_GEOMETRY]);
         pipeline->base.gs_copy_shader = radv_shader_ref(pipeline_obj->shaders[i]);
      } else {
         pipeline->base.shaders[s] = radv_shader_ref(pipeline_obj->shaders[i]);
      }
   }

   /* PS5: an object whose shaders don't fit the stages asked for is a miss (a cached task+mesh
    * pipeline came back without its mesh shader, and creating it then read input-assembly state
    * it does not have): the pipeline is compiled again. */
   const bool lost_mesh = (pipeline->active_stages & VK_SHADER_STAGE_MESH_BIT_EXT) &&
                          !pipeline->base.shaders[MESA_SHADER_MESH];
   const bool stray_copy = pipeline->base.gs_copy_shader && !pipeline->base.shaders[MESA_SHADER_GEOMETRY];
   const struct radv_shader *vs = pipeline->base.shaders[MESA_SHADER_VERTEX];
   const bool has_gs_passes = vs && vs->info.gs_compute == RADV_GS_COMPUTE_RAST;
   if (lost_mesh || stray_copy || has_gs_passes != (pipeline_obj->data_size != 0) ||
       (has_gs_passes && !radv_restore_gs_compute(device, pipeline, gfx_state, pipeline_obj))) {
      for (unsigned s = 0; s < MESA_VULKAN_SHADER_STAGES; s++) {
         if (pipeline->base.shaders[s]) {
            radv_shader_unref(device, pipeline->base.shaders[s]);
            pipeline->base.shaders[s] = NULL;
         }
      }
      if (pipeline->base.gs_copy_shader) {
         radv_shader_unref(device, pipeline->base.gs_copy_shader);
         pipeline->base.gs_copy_shader = NULL;
      }
      vk_pipeline_cache_object_unref(&device->vk, &pipeline_obj->base);
      *found_in_application_cache = false;
      return false;
   }

   pipeline->base.cache_object = &pipeline_obj->base;
   return true;
}

bool
radv_compute_pipeline_cache_search(struct radv_device *device, struct vk_pipeline_cache *cache,
                                   struct radv_compute_pipeline *pipeline, bool *found_in_application_cache)
{
   struct radv_pipeline_cache_object *pipeline_obj;

   pipeline_obj = radv_pipeline_cache_object_search(device, cache, &pipeline->base, found_in_application_cache);
   if (!pipeline_obj)
      return false;

   if (pipeline_obj->num_shaders != 1 || !pipeline_obj->shaders[0]) {
      fprintf(stderr, "radv/ps5: cached compute pipeline %016llx has no shader; compiled again\n",
              (unsigned long long)pipeline->base.pipeline_hash);
      vk_pipeline_cache_object_unref(&device->vk, &pipeline_obj->base);
      return false;
   }
   pipeline->base.shaders[MESA_SHADER_COMPUTE] = radv_shader_ref(pipeline_obj->shaders[0]);

   pipeline->base.cache_object = &pipeline_obj->base;
   return true;
}

void
radv_pipeline_cache_insert(struct radv_device *device, struct vk_pipeline_cache *cache, struct radv_pipeline *pipeline)
{
   if (radv_is_cache_disabled(&device->compiler_info, cache))
      return;

   if (!cache)
      cache = device->mem_cache;

   /* Count shaders */
   unsigned num_shaders = 0;
   for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; ++i)
      num_shaders += pipeline->shaders[i] ? 1 : 0;
   num_shaders += pipeline->gs_copy_shader ? 1 : 0;
   if (num_shaders == 0) {
      fprintf(stderr, "radv/ps5: pipeline %016llx has no shader, not cached\n",
              (unsigned long long)pipeline->pipeline_hash);
      return;
   }

   struct radv_pipeline_cache_object *pipeline_obj;
   const struct radv_gs_compute_pipeline *gs = pipeline->gs_compute;
   unsigned data_size = 0;
   if (gs) {
      const size_t nir_size = gs->deferred_vs ? gs->deferred_vs->nir_size : 0;
      if (nir_size > UINT32_MAX - sizeof(struct radv_gs_cache_data))
         return;
      data_size = sizeof(struct radv_gs_cache_data) + nir_size;
      for (unsigned i = 0; i < RADV_GS_COMPUTE_SHADERS; ++i)
         num_shaders += gs->shaders[i] != NULL;
   }
   pipeline_obj = radv_pipeline_cache_object_create(&device->vk, num_shaders, pipeline->blake3, data_size);

   if (!pipeline_obj)
      return;

   unsigned idx = 0;
   for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; ++i) {
      if (pipeline->shaders[i])
         pipeline_obj->shaders[idx++] = radv_shader_ref(pipeline->shaders[i]);
   }
   /* Place the GS copy-shader after all other stages */
   if (pipeline->gs_copy_shader)
      pipeline_obj->shaders[idx++] = radv_shader_ref(pipeline->gs_copy_shader);

   if (gs) {
      struct radv_gs_cache_data *data = pipeline_obj->data;
      data->info = gs->info;
      data->tess = gs->tess;
      data->vs_outputs = gs->vs_outputs;
      if (gs->deferred_vs) {
         data->vs_key = gs->deferred_vs->key;
         data->nir_size = gs->deferred_vs->nir_size;
         memcpy(data + 1, gs->deferred_vs->nir, data->nir_size);
      }
      for (unsigned i = 0; i < RADV_GS_COMPUTE_SHADERS; ++i) {
         if (gs->shaders[i]) {
            data->mask |= BITFIELD_BIT(i);
            pipeline_obj->shaders[idx++] = radv_shader_ref(gs->shaders[i]);
         }
      }
   }

   assert(idx == num_shaders);

   /* Add the object to the cache */
   pipeline->cache_object = vk_pipeline_cache_add_object(cache, &pipeline_obj->base);
}

struct radv_ray_tracing_group_cache_data {
   uint32_t ahit_isec_stack_size : 31;
   uint32_t has_shader : 1;
};

struct radv_ray_tracing_stage_cache_data {
   uint32_t stack_size : 30;
   uint32_t has_shader : 1;
   uint32_t needs_nir : 1;
   uint8_t blake3[BLAKE3_KEY_LEN];
   struct radv_ray_tracing_stage_info info;
};

struct radv_ray_tracing_pipeline_cache_data {
   uint32_t has_traversal_shader : 1;
   uint32_t is_library : 1;
   uint32_t num_stages;
   uint32_t num_groups;
   uint32_t traversal_stack_size;
   struct radv_ray_tracing_stage_cache_data stages[];
};

bool
radv_ray_tracing_pipeline_cache_search(struct radv_device *device, struct vk_pipeline_cache *cache,
                                       struct radv_ray_tracing_pipeline *pipeline, bool *found_in_application_cache)
{
   struct radv_pipeline_cache_object *pipeline_obj;

   pipeline_obj = radv_pipeline_cache_object_search(device, cache, &pipeline->base.base, found_in_application_cache);
   if (!pipeline_obj)
      return false;

   struct radv_ray_tracing_pipeline_cache_data *data = pipeline_obj->data;
   struct radv_ray_tracing_group_cache_data *group_data = (void *)&data->stages[data->num_stages];

   bool complete = true;
   unsigned idx = 0;

   if (data->has_traversal_shader) {
      pipeline->base.base.shaders[MESA_SHADER_INTERSECTION] = radv_shader_ref(pipeline_obj->shaders[idx++]);
      pipeline->traversal_stack_size = data->traversal_stack_size;
   }

   const uint32_t num_stages = data->num_stages;
   for (unsigned i = 0; i < num_stages; i++) {
      pipeline->stages[i].stack_size = data->stages[i].stack_size;
      pipeline->stages[i].info = data->stages[i].info;
      memcpy(pipeline->stages[i].blake3, data->stages[i].blake3, sizeof(pipeline->stages[i].blake3));
      pipeline->stages[i].needs_nir = data->stages[i].needs_nir;

      if (data->stages[i].has_shader)
         pipeline->stages[i].shader = radv_shader_ref(pipeline_obj->shaders[idx++]);

      if (pipeline->stages[i].needs_nir) {
         pipeline->stages[i].nir = radv_pipeline_cache_lookup_nir_handle(&device->compiler_info, cache, pipeline->stages[i].blake3);
         complete &= pipeline->stages[i].nir != NULL;
      }
   }
   for (unsigned i = 0; i < data->num_groups; ++i) {
      if (group_data[i].has_shader) {
         pipeline->groups[i].ahit_isec_shader = radv_shader_ref(pipeline_obj->shaders[idx++]);
         if (pipeline->groups[i].any_hit_shader != VK_SHADER_UNUSED_KHR)
            pipeline->stages[pipeline->groups[i].any_hit_shader].stack_size = group_data[i].ahit_isec_stack_size;
         if (pipeline->groups[i].intersection_shader != VK_SHADER_UNUSED_KHR)
            pipeline->stages[pipeline->groups[i].intersection_shader].stack_size = group_data[i].ahit_isec_stack_size;
      }
   }

   assert(idx == pipeline_obj->num_shaders);

   pipeline->base.base.cache_object = &pipeline_obj->base;
   return complete;
}

void
radv_ray_tracing_pipeline_cache_insert(struct radv_device *device, struct vk_pipeline_cache *cache,
                                       struct radv_ray_tracing_pipeline *pipeline, unsigned num_stages,
                                       unsigned num_groups)
{
   if (radv_is_cache_disabled(&device->compiler_info, cache))
      return;

   if (!cache)
      cache = device->mem_cache;

   /* Skip insertion on cache hit.
    * This branch can be triggered if a cache_object was found but not all NIR shaders could be
    * looked up. The cache_object is already complete in that case.
    */
   if (pipeline->base.base.cache_object)
      return;

   /* Count compiled shaders excl. library shaders */
   unsigned num_shaders = pipeline->base.base.shaders[MESA_SHADER_INTERSECTION] ? 1 : 0;
   for (unsigned i = 0; i < num_stages; ++i)
      num_shaders += pipeline->stages[i].shader ? 1 : 0;
   for (unsigned i = 0; i < num_groups; ++i)
      num_shaders += pipeline->groups[i].ahit_isec_shader ? 1 : 0;

   uint32_t data_size = sizeof(struct radv_ray_tracing_pipeline_cache_data) +
                        num_stages * sizeof(struct radv_ray_tracing_stage_cache_data) +
                        num_groups * sizeof(struct radv_ray_tracing_group_cache_data);

   struct radv_pipeline_cache_object *pipeline_obj =
      radv_pipeline_cache_object_create(&device->vk, num_shaders, pipeline->base.base.blake3, data_size);
   struct radv_ray_tracing_pipeline_cache_data *data = pipeline_obj->data;
   struct radv_ray_tracing_group_cache_data *group_data = (void *)&data->stages[num_stages];

   data->is_library = !!(pipeline->base.base.create_flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR);
   data->has_traversal_shader = !!pipeline->base.base.shaders[MESA_SHADER_INTERSECTION];

   unsigned idx = 0;
   if (data->has_traversal_shader) {
      pipeline_obj->shaders[idx++] = radv_shader_ref(pipeline->base.base.shaders[MESA_SHADER_INTERSECTION]);
      data->traversal_stack_size = pipeline->traversal_stack_size;
   }

   data->num_stages = num_stages;
   data->num_groups = num_groups;

   for (unsigned i = 0; i < num_stages; ++i) {
      data->stages[i].stack_size = pipeline->stages[i].stack_size;
      data->stages[i].info = pipeline->stages[i].info;
      data->stages[i].has_shader = !!pipeline->stages[i].shader;
      data->stages[i].needs_nir = data->is_library && pipeline->stages[i].nir;
      memcpy(data->stages[i].blake3, pipeline->stages[i].blake3, sizeof(pipeline->stages[i].blake3));

      if (pipeline->stages[i].shader)
         pipeline_obj->shaders[idx++] = radv_shader_ref(pipeline->stages[i].shader);
   }
   for (unsigned i = 0; i < num_groups; ++i) {
      if (pipeline->groups[i].ahit_isec_shader) {
         group_data[i].has_shader = true;
         pipeline_obj->shaders[idx++] = radv_shader_ref(pipeline->groups[i].ahit_isec_shader);

         uint32_t shader_idx = pipeline->groups[i].any_hit_shader;
         if (shader_idx == VK_SHADER_UNUSED_KHR)
            shader_idx = pipeline->groups[i].intersection_shader;
         assert(shader_idx != VK_SHADER_UNUSED_KHR);
         assert(pipeline->stages[shader_idx].stack_size < (1u << 31));
         group_data[i].ahit_isec_stack_size = pipeline->stages[shader_idx].stack_size;
      }
   }
   assert(idx == num_shaders);

   /* Add the object to the cache */
   pipeline->base.base.cache_object = vk_pipeline_cache_add_object(cache, &pipeline_obj->base);
}

nir_shader *
radv_pipeline_cache_lookup_nir(const struct radv_compiler_info *compiler_info, struct vk_pipeline_cache *cache,
                               mesa_shader_stage stage, const blake3_hash key)
{
   if (radv_is_cache_disabled(compiler_info, cache))
      return NULL;

   if (!cache)
      cache = compiler_info->mem_cache;

   return vk_pipeline_cache_lookup_nir(cache, key, sizeof(blake3_hash), &compiler_info->nir_options[stage], NULL, NULL);
}

void
radv_pipeline_cache_insert_nir(const struct radv_compiler_info *compiler_info, struct vk_pipeline_cache *cache,
                               const blake3_hash key, const nir_shader *nir)
{
   if (radv_is_cache_disabled(compiler_info, cache))
      return;

   if (!cache)
      cache = compiler_info->mem_cache;

   vk_pipeline_cache_add_nir(cache, key, sizeof(blake3_hash), nir);
}

struct vk_pipeline_cache_object *
radv_pipeline_cache_lookup_nir_handle(const struct radv_compiler_info *compiler_info, struct vk_pipeline_cache *cache,
                                      const uint8_t *blake3)
{
   if (radv_is_cache_disabled(compiler_info, cache))
      return NULL;

   if (!cache)
      cache = compiler_info->mem_cache;

   return vk_pipeline_cache_lookup_object(cache, blake3, BLAKE3_KEY_LEN, &vk_raw_data_cache_object_ops, NULL);
}

struct nir_shader *
radv_pipeline_cache_handle_to_nir(const struct radv_compiler_info *compiler_info,
                                  struct vk_pipeline_cache_object *object)
{
   struct blob_reader blob;
   struct vk_raw_data_cache_object *nir_object = container_of(object, struct vk_raw_data_cache_object, base);
   blob_reader_init(&blob, nir_object->data, nir_object->data_size);
   nir_shader *nir = nir_deserialize(NULL, NULL, &blob);

   if (blob.overrun) {
      ralloc_free(nir);
      return NULL;
   }
   nir->options = &compiler_info->nir_options[nir->info.stage];

   return nir;
}

struct vk_pipeline_cache_object *
radv_pipeline_cache_nir_to_handle(struct radv_device *device, struct vk_pipeline_cache *cache, struct nir_shader *nir,
                                  const uint8_t *blake3, bool cached)
{
   if (!cache)
      cache = device->mem_cache;

   struct blob blob;
   blob_init(&blob);
   nir_serialize(&blob, nir, true);

   if (blob.out_of_memory) {
      blob_finish(&blob);
      return NULL;
   }

   void *data;
   size_t size;
   blob_finish_get_buffer(&blob, &data, &size);
   struct vk_pipeline_cache_object *object;

   if (cached && !radv_is_cache_disabled(&device->compiler_info, cache)) {
      object = vk_pipeline_cache_create_and_insert_object(cache, blake3, BLAKE3_KEY_LEN, data, size,
                                                          &vk_raw_data_cache_object_ops);
   } else {
      struct vk_raw_data_cache_object *nir_object =
         vk_raw_data_cache_object_create(&device->vk, blake3, BLAKE3_KEY_LEN, data, size);
      object = nir_object ? &nir_object->base : NULL;
   }

   free(data);
   return object;
}

VkResult
radv_pipeline_cache_get_binaries(struct radv_device *device, const VkAllocationCallbacks *pAllocator,
                                 const unsigned char *blake3, struct util_dynarray *pipeline_binaries,
                                 uint32_t *num_binaries, bool *found_in_internal_cache)
{
   struct vk_pipeline_cache *cache = device->mem_cache;
   VkResult result;

   *found_in_internal_cache = false;

   if (radv_is_cache_disabled(&device->compiler_info, cache))
      return VK_SUCCESS;

   struct vk_pipeline_cache_object *object =
      vk_pipeline_cache_lookup_object(cache, blake3, BLAKE3_KEY_LEN, &radv_pipeline_ops, NULL);
   if (!object)
      return VK_SUCCESS;

   struct radv_pipeline_cache_object *pipeline_obj = container_of(object, struct radv_pipeline_cache_object, base);

   bool complete = true;
   bool is_rt = false;
   for (unsigned i = 0; i < pipeline_obj->num_shaders; i++) {
      if (mesa_shader_stage_is_rt(pipeline_obj->shaders[i]->info.stage)) {
         is_rt = true;
         break;
      }
   }

   /* A shader binary alone cannot represent deferred vertex input or the
    * mapping of the compute passes. Keep these out of the binary API. */
   if (!is_rt && pipeline_obj->data_size) {
      vk_pipeline_cache_object_unref(&device->vk, &pipeline_obj->base);
      return VK_SUCCESS;
   }

   if (is_rt) {
      struct radv_ray_tracing_pipeline_cache_data *data = pipeline_obj->data;
      struct radv_shader *traversal_shader = NULL;
      unsigned idx = 0;

      if (data->has_traversal_shader)
         traversal_shader = pipeline_obj->shaders[idx++];

      for (unsigned i = 0; i < data->num_stages; i++) {
         const struct radv_ray_tracing_stage_cache_data *stage_data = &data->stages[i];
         struct vk_pipeline_cache_object *nir = NULL;
         struct radv_shader *shader = NULL;

         if (stage_data->has_shader)
            shader = pipeline_obj->shaders[idx++];

         if (data->is_library)
            nir = radv_pipeline_cache_lookup_nir_handle(&device->compiler_info, cache, data->stages[i].blake3);

         result = radv_create_pipeline_binary_from_rt_shader(device, pAllocator, shader, false, data->stages[i].blake3,
                                                             &stage_data->info, stage_data->stack_size, nir,
                                                             pipeline_binaries, num_binaries);

         if (data->is_library)
            complete &= nir != NULL;

         if (nir)
            vk_pipeline_cache_object_unref(&device->vk, nir);

         if (result != VK_SUCCESS)
            goto fail;
      }

      if (traversal_shader) {
         result = radv_create_pipeline_binary_from_rt_shader(device, pAllocator, traversal_shader, true,
                                                             traversal_shader->hash, NULL, 0, NULL, pipeline_binaries,
                                                             num_binaries);
         if (result != VK_SUCCESS)
            goto fail;
      }
   } else {
      struct radv_shader *gs_copy_shader = NULL;

      for (unsigned i = 0; i < pipeline_obj->num_shaders; i++) {
         struct radv_shader *shader = pipeline_obj->shaders[i];
         mesa_shader_stage s = shader->info.stage;

         if (s == MESA_SHADER_VERTEX && i > 0) {
            /* The GS copy-shader is a VS placed after all other stages */
            gs_copy_shader = shader;
         } else {
            result =
               radv_create_pipeline_binary_from_shader(device, pAllocator, shader, pipeline_binaries, num_binaries);
            if (result != VK_SUCCESS)
               goto fail;
         }
      }

      if (gs_copy_shader) {
         result = radv_create_pipeline_binary_from_shader(device, pAllocator, gs_copy_shader, pipeline_binaries,
                                                          num_binaries);
         if (result != VK_SUCCESS)
            goto fail;
      }
   }

   *found_in_internal_cache = complete;

fail:
   vk_pipeline_cache_object_unref(&device->vk, &pipeline_obj->base);
   return result;
}
