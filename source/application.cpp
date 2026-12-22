#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#include "application.hpp"

#include <imgui.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4100 4244 4267 4456 4457 4701 4702 4703 6385 6386)
#endif
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#ifdef _MSC_VER
#pragma warning(pop)
#endif

namespace application {

// ============================================================================
// Константы и вспомогательные типы
// ============================================================================

constexpr uint32_t MAX_LIGHTS = 32;
constexpr uint32_t MAX_MODELS = 64;
constexpr uint32_t SHADOW_MAP_SIZE = 2048;
constexpr VkFormat TEXTURE_FORMAT = VK_FORMAT_R8G8B8A8_SRGB;
constexpr int MESH_CUBE = 0;
constexpr int MESH_FLOOR = 1;
constexpr int MESH_WALL = 2;

enum TextureSlot : int {
    TEX_BAICAL = 0,
    TEX_OCEAN,
    TEX_STARS,
    TEX_SPECULAR_BAICAL,
    TEX_SPECULAR_OCEAN,
    TEX_SPECULAR_STARS,
    TEX_FLOOR,
    TEX_WHITE,
    TEX_BLACK,
    TEXTURE_COUNT
};

enum MaterialSlot : int {
    MAT_BAICAL = 0,
    MAT_OCEAN,
    MAT_STARS,
    MAT_SOLID,
    MAT_FLOOR,
    MATERIAL_COUNT
};

enum SamplingMode : int {
    SAMPLING_EMBOSS = 0,
    SAMPLING_CHROMATIC = 1,
    SAMPLING_VORTEX = 2
};

struct Vertex {
    glm::vec3 position;
    glm::vec3 normal;
    glm::vec2 uv;
};

// Набор №0: общие данные сцены
struct SceneUniforms {
    alignas(16) glm::mat4 view_projection;
    alignas(16) glm::vec4 camera_position;
    alignas(16) glm::vec4 ambient;
    alignas(16) glm::vec4 light_direction;
    alignas(16) glm::vec4 light_color_intensity;
    alignas(16) glm::uvec4 light_counts;

    // ЛР4: матрицы света и параметры теней.
    alignas(16) glm::mat4 light_view_projection;       // солнце
    alignas(16) glm::mat4 spot_light_view_projection;  // прожектор №0
    alignas(16) glm::vec4 shadow_params;
    // x — constant bias, y — slope/normal bias,
    // z — тени солнца включены, w — тени прожектора включены.
    alignas(16) glm::vec4 shadow_extra;
    // x — сила затемнения тени (0..1): насколько сильно тень солнца
    // гасит суммарный свет сцены, чтобы она читалась при нескольких лампах.
};
static_assert(sizeof(SceneUniforms) % 16 == 0, "std140 alignment");

// Набор №1: свойства конкретной модели
struct ModelUniforms {
    alignas(16) glm::mat4 model;
    alignas(16) glm::mat4 normal_matrix;
    alignas(16) glm::vec4 tint;     // RGB — оттенок альбедо
    alignas(16) glm::vec4 specular; // RGB — цвет блика, W — shininess
    alignas(16) glm::vec4 params;   // X — сила specular, Y — сила emissive
};
static_assert(sizeof(ModelUniforms) % 16 == 0, "std140 alignment");

// Источники света. Хранятся в Shader Storage Buffer Objects 
// (SSBO, set = 0, binding = 1 и binding = 2)
struct PointLight {
    alignas(16) glm::vec4 position;
    alignas(16) glm::vec4 color;
    alignas(16) glm::vec4 atten;
};

struct SpotLight {
    alignas(16) glm::vec4 position;
    alignas(16) glm::vec4 direction;
    alignas(16) glm::vec4 color;
    alignas(16) glm::vec4 atten;
    alignas(16) glm::vec4 angles;
};

// Параметры нетривиального сэмплирования. Передаются только через
// push-константы, их нельзя добавлять их в структуру свойств модели в UBO.
struct SamplingPushConstants {
    float time;
    uint32_t flags; // bit 0 — включить эффект
    uint32_t mode;  // 0 — emboss, 1 — chromatic
    float strength;
    alignas(16) glm::vec4 tint;
};
static_assert(sizeof(SamplingPushConstants) == 32, "push constant layout");

// Push-константы маркеров ламп
struct MarkerPushConstants {
    alignas(16) glm::mat4 model;
    alignas(16) glm::vec4 color;
};

// Push-константы depth-only shadow-конвейера
struct ShadowPushConstants {
    alignas(16) glm::mat4 light_view_projection;
    alignas(16) glm::mat4 model;
};
static_assert(sizeof(ShadowPushConstants) == 128, "shadow push constant layout");

struct Texture {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    uint32_t width = 0;
    uint32_t height = 0;
};

// Геометрия лежит в device-local памяти (VRAM), загружается через staging.
struct Mesh {
    VkBuffer vertex_buffer = VK_NULL_HANDLE;
    VmaAllocation vertex_allocation = VK_NULL_HANDLE;
    VkBuffer index_buffer = VK_NULL_HANDLE;
    VmaAllocation index_allocation = VK_NULL_HANDLE;
    uint32_t index_count = 0;
};

struct Material {
    const char* name = "";
    int albedo_texture = -1;
    int specular_texture = -1; // -1 → чёрная заглушка 1x1
    int emissive_texture = -1; // -1 → чёрная заглушка 1x1
    VkDescriptorSet descriptor_set = VK_NULL_HANDLE;

    glm::vec3 tint = glm::vec3(1.0f);
    glm::vec3 specular_color = glm::vec3(1.0f);
    float shininess = 32.0f;
    float specular_strength = 0.5f;
    float emissive_strength = 0.0f;
};

struct SceneObject {
    int material = MAT_BAICAL;
    int mesh = MESH_CUBE; // куб или пол
    // Трансформации задаются из панели для каждого объекта независимо.
    glm::vec3 position = glm::vec3(0.0f);
    glm::vec3 rotation_deg = glm::vec3(0.0f);
    glm::vec3 scale = glm::vec3(1.0f);

    bool fancy_sampling = false;
    int sampling_mode = SAMPLING_CHROMATIC;
    float sampling_strength = 2.0f;
    glm::vec3 sampling_tint = glm::vec3(1.0f);
};

const char* const MATERIAL_NAMES[MATERIAL_COUNT] = {
    "Байкал (albedo + specular)",
    "Океан (albedo + specular)",
    "Звёзды (albedo + emissive)",
    "Без текстуры (нежно-голубой)",
    "Пол (текстура)"
};

// ============================================================================
// Глобальное состояние приложения
// ============================================================================

Mesh cube_mesh;
Mesh spot_cone_mesh;
Mesh floor_mesh;
Mesh wall_mesh;

std::vector<Texture> textures;
std::vector<Material> materials;
std::vector<SceneObject> scene_objects;

VkPipelineLayout vk_pipeline_layout = VK_NULL_HANDLE;
VkPipeline vk_pipeline = VK_NULL_HANDLE;
VkPipelineLayout vk_marker_pipeline_layout = VK_NULL_HANDLE;
VkPipeline vk_marker_pipeline = VK_NULL_HANDLE;
VkPipeline vk_spot_cone_pipeline = VK_NULL_HANDLE;
bool show_light_markers = true;

// ЛР4: карты теней и depth-only конвейер.
VkImage vk_shadow_image = VK_NULL_HANDLE;
VmaAllocation vk_shadow_allocation = VK_NULL_HANDLE;
VkImageView vk_shadow_view = VK_NULL_HANDLE;

VkImage vk_spot_shadow_image = VK_NULL_HANDLE;
VmaAllocation vk_spot_shadow_allocation = VK_NULL_HANDLE;
VkImageView vk_spot_shadow_view = VK_NULL_HANDLE;

VkSampler vk_shadow_sampler = VK_NULL_HANDLE;
VkPipelineLayout vk_shadow_pipeline_layout = VK_NULL_HANDLE;
VkPipeline vk_shadow_pipeline = VK_NULL_HANDLE;

VkBuffer vk_scene_buffer = VK_NULL_HANDLE;
VmaAllocation vk_scene_buffer_allocation = VK_NULL_HANDLE;
void* vk_scene_buffer_memory = nullptr;

VkBuffer vk_model_buffer = VK_NULL_HANDLE;
VmaAllocation vk_model_buffer_allocation = VK_NULL_HANDLE;
void* vk_model_buffer_memory = nullptr;
VkDeviceSize vk_model_stride = 0;

std::vector<PointLight> point_lights;
std::vector<SpotLight> spot_lights;

VkBuffer vk_point_light_buffer = VK_NULL_HANDLE;
VmaAllocation vk_point_light_allocation = VK_NULL_HANDLE;
void* vk_point_light_memory = nullptr;

VkBuffer vk_spot_light_buffer = VK_NULL_HANDLE;
VmaAllocation vk_spot_light_allocation = VK_NULL_HANDLE;
void* vk_spot_light_memory = nullptr;

VkDescriptorSetLayout vk_layout_scene = VK_NULL_HANDLE;
VkDescriptorSetLayout vk_layout_material = VK_NULL_HANDLE;
VkDescriptorPool vk_descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet vk_set_scene = VK_NULL_HANDLE;

VkCommandPool vk_transfer_command_pool = VK_NULL_HANDLE;
VkFence vk_transfer_fence = VK_NULL_HANDLE;

// Камера
glm::vec3 camera_pos = glm::vec3(0.0f, 0.5f, 5.6f);
glm::vec3 camera_front = glm::vec3(0.0f, 0.0f, -1.0f);
glm::vec3 camera_up = glm::vec3(0.0f, 1.0f, 0.0f);
float camera_yaw = -90.0f;
float camera_pitch = 0.0f;
float camera_fov = 45.0f;
bool is_perspective_mode = true;

// Свет
float dir_light_direction[3] = {-0.55f, -0.45f, -0.75f};
float dir_light_color[3] = {1.0f, 1.0f, 0.9f};
float dir_light_intensity = 1.4f;
float ambient_color[3] = {0.02f, 0.025f, 0.035f};

bool night_mode = false;
// Отладочный режим: показывать только вклад блика (specular), без albedo
bool show_specular_only = false;
// параметры теней
bool shadows_enabled = true;
bool spot_shadows_enabled = true;
bool show_shadow_debug = false;
float shadow_ortho_size = 6.0f;
float shadow_bias_constant = 0.0015f;
float shadow_bias_slope = 0.5f;
// Насколько сильно тень солнца гасит весь свет сцены (0 — не гасит,
// 1 — в тени остаётся только emissive). Помогает видеть тень при лампах.
float shadow_strength = 0.5f;
// То же для тени прожектора №0: тень гасит заполняющий свет внутри конуса.
float spot_shadow_strength = 0.5f;
// Скорость течения времени в нетривиальном сэмплировании
float sampling_speed = 1.0f;

// Данные, подготовленные в update() и загруженные в GPU в render() уже
// после того, как graphics::internal::prepare() дождался fence кадра.
SceneUniforms pending_scene{};
std::vector<ModelUniforms> pending_models;
// Накопленная фаза анимации эффекта
float effect_phase = 0.0f;
double last_update_time = -1.0;

// ============================================================================
// Вспомогательные функции
// ============================================================================

std::string resolveAssetPath(const std::string& relative) {
    static const char* const prefixes[] = {"", "../", "../../", "../../../"};
    for (const char* prefix : prefixes) {
        std::string candidate = std::string(prefix) + relative;
        std::ifstream file(candidate, std::ios::binary);
        if (file.good()) {
            return candidate;
        }
    }
    return relative;
}

VkDeviceSize alignUp(VkDeviceSize value, VkDeviceSize alignment) {
    if (alignment == 0) {
        return value;
    }
    return ((value + alignment - 1) / alignment) * alignment;
}

VkShaderModule loadShaderModule(const char* path, VkDevice device) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::cerr << "Failed to open shader file: " << path << "\n";
        return VK_NULL_HANDLE;
    }
    const size_t size = static_cast<size_t>(file.tellg());
    std::vector<uint32_t> buffer(size / sizeof(uint32_t));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(size));
    file.close();

    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = size;
    info.pCode = buffer.data();

    VkShaderModule result = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device, &info, nullptr, &result) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return result;
}

bool beginSingleTimeCommands(VkCommandBuffer& command_buffer) {
    auto& ctx = graphics::internal::context;

    VkCommandBufferAllocateInfo alloc_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = vk_transfer_command_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1};

    if (vkAllocateCommandBuffers(ctx.device, &alloc_info, &command_buffer) != VK_SUCCESS) {
        return false;
    }

    VkCommandBufferBeginInfo begin_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};

    return vkBeginCommandBuffer(command_buffer, &begin_info) == VK_SUCCESS;
}

void endSingleTimeCommands(VkCommandBuffer command_buffer) {
    auto& ctx = graphics::internal::context;

    vkEndCommandBuffer(command_buffer);

    VkSubmitInfo submit_info{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &command_buffer};

    vkQueueSubmit(ctx.graphics_queue, 1, &submit_info, vk_transfer_fence);
    vkWaitForFences(ctx.device, 1, &vk_transfer_fence, VK_TRUE, UINT64_MAX);
    vkResetFences(ctx.device, 1, &vk_transfer_fence);
    vkFreeCommandBuffers(ctx.device, vk_transfer_command_pool, 1, &command_buffer);
}

void transitionImageLayout(VkCommandBuffer command_buffer, VkImage image,
                           VkImageLayout old_layout, VkImageLayout new_layout,
                           VkAccessFlags src_access, VkAccessFlags dst_access,
                           VkPipelineStageFlags src_stage,
                           VkPipelineStageFlags dst_stage) {
    VkImageMemoryBarrier barrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = src_access,
        .dstAccessMask = dst_access,
        .oldLayout = old_layout,
        .newLayout = new_layout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1}};

    vkCmdPipelineBarrier(command_buffer, src_stage, dst_stage, 0,
                         0, nullptr, 0, nullptr, 1, &barrier);
}

bool createDeviceBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                        VkBuffer& buffer, VmaAllocation& allocation) {
    VkBufferCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE};

    VmaAllocationCreateInfo alloc_info{};
    alloc_info.usage = VMA_MEMORY_USAGE_AUTO;

    return vmaCreateBuffer(graphics::internal::context.allocator, &info, &alloc_info,
                           &buffer, &allocation, nullptr) == VK_SUCCESS;
}

// ЛР4: карта теней - depth-only изображение с возможностью сэмплирования.
bool createShadowImage(uint32_t size, VkImage& image, VmaAllocation& allocation,
                       VkImageView& view) {
    auto& ctx = graphics::internal::context;

    VkImageCreateInfo image_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_D32_SFLOAT,
        .extent = {size, size, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                 VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};

    VmaAllocationCreateInfo alloc_info{};
    alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

    if (vmaCreateImage(ctx.allocator, &image_info, &alloc_info,
                       &image, &allocation, nullptr) != VK_SUCCESS) {
        std::cerr << "Failed to create shadow map image\n";
        return false;
    }

    VkImageViewCreateInfo view_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_D32_SFLOAT,
        .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1}};

    if (vkCreateImageView(ctx.device, &view_info, nullptr, &view) != VK_SUCCESS) {
        std::cerr << "Failed to create shadow map view\n";
        return false;
    }

    return true;
}

// UV, нормали и позиции всех граней генерируются процедурно
void addQuad(std::vector<Vertex>& vertices, std::vector<uint32_t>& indices,
             const glm::vec3& center, const glm::vec3& tangent_u,
             const glm::vec3& tangent_v, const glm::vec3& normal, float uv_scale) {
    const uint32_t base = static_cast<uint32_t>(vertices.size());
    const glm::vec3 u = tangent_u * 0.5f;
    const glm::vec3 v = tangent_v * 0.5f;

    vertices.push_back({center - u - v, normal, {0.0f, uv_scale}});
    vertices.push_back({center + u - v, normal, {uv_scale, uv_scale}});
    vertices.push_back({center + u + v, normal, {uv_scale, 0.0f}});
    vertices.push_back({center - u + v, normal, {0.0f, 0.0f}});

    indices.insert(indices.end(), {
        base + 0, base + 1, base + 2,
        base + 2, base + 3, base + 0
    });
}

void buildCubeGeometry(std::vector<Vertex>& vertices, std::vector<uint32_t>& indices) {
    const glm::vec3 px(1.0f, 0.0f, 0.0f);
    const glm::vec3 py(0.0f, 1.0f, 0.0f);
    const glm::vec3 pz(0.0f, 0.0f, 1.0f);

    addQuad(vertices, indices, {0.0f, 0.0f, 0.5f}, px, py, pz, 1.0f);
    addQuad(vertices, indices, {0.0f, 0.0f, -0.5f}, -px, py, -pz, 1.0f);
    addQuad(vertices, indices, {0.5f, 0.0f, 0.0f}, -pz, py, px, 1.0f);
    addQuad(vertices, indices, {-0.5f, 0.0f, 0.0f}, pz, py, -px, 1.0f);
    addQuad(vertices, indices, {0.0f, 0.5f, 0.0f}, px, -pz, py, 1.0f);
    addQuad(vertices, indices, {0.0f, -0.5f, 0.0f}, px, pz, -py, 1.0f);
}

// Пол: одна большая плоскость в XZ с нормалью вверх. Конвейер не отсекает
// задние грани, а освещение считается по нормали +Y, поэтому при взгляде
// снизу на полу видна та же карта теней.
void buildPlaneGeometry(std::vector<Vertex>& vertices, std::vector<uint32_t>& indices) {
    addQuad(vertices, indices,
            glm::vec3(0.0f, 0.0f, 0.0f),
            glm::vec3(12.0f, 0.0f, 0.0f),
            glm::vec3(0.0f, 0.0f, 12.0f),
            glm::vec3(0.0f, 1.0f, 0.0f),
            4.0f);
}

// Задняя стенка: вертикальная плоскость в XY с нормалью +Z. Стоит за сценой
// и принимает тень от кубов, чтобы shadow mapping было видно не только на полу.
void buildWallGeometry(std::vector<Vertex>& vertices, std::vector<uint32_t>& indices) {
    addQuad(vertices, indices,
            glm::vec3(0.0f, 0.0f, 0.0f),
            glm::vec3(12.0f, 0.0f, 0.0f),
            glm::vec3(0.0f, 12.0f, 0.0f),
            glm::vec3(0.0f, 0.0f, 1.0f),
            4.0f);
}

// Каркас конуса прожектора. Линии рисуются отдельным конвейером с топологией LINE_LIST.
void buildSpotConeGeometry(std::vector<Vertex>& vertices, std::vector<uint32_t>& indices) {
    constexpr int segments = 24;
    const glm::vec3 up(0.0f, 1.0f, 0.0f);

    vertices.push_back({glm::vec3(0.0f), up, glm::vec2(0.0f)});
    for (int i = 0; i < segments; ++i) {
        const float angle = 6.28318530718f * static_cast<float>(i) /
                            static_cast<float>(segments);
        vertices.push_back({glm::vec3(std::cos(angle), 1.0f, std::sin(angle)), up,
                            glm::vec2(0.0f)});
    }

    for (int i = 0; i < segments; ++i) {
        const uint32_t current = 1u + static_cast<uint32_t>(i);
        const uint32_t next = 1u + static_cast<uint32_t>((i + 1) % segments);

        // Восемь образующих от вершины — достаточно, чтобы читался конус,
        if (i % 3 == 0) {
            indices.insert(indices.end(), {0u, current});
        }
        // Окружность основания
        indices.insert(indices.end(), {current, next});
    }
}

bool createMesh(const std::vector<Vertex>& vertices, const std::vector<uint32_t>& indices,
                Mesh& mesh) {
    auto& ctx = graphics::internal::context;

    const VkDeviceSize vertex_size = sizeof(Vertex) * vertices.size();
    const VkDeviceSize index_size = sizeof(uint32_t) * indices.size();
    const VkDeviceSize staging_size = vertex_size + index_size;

    VkBuffer staging_buffer = VK_NULL_HANDLE;
    VmaAllocation staging_allocation = VK_NULL_HANDLE;
    VmaAllocationInfo staging_info{};

    VkBufferCreateInfo staging_buffer_info{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = staging_size,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE};

    VmaAllocationCreateInfo staging_alloc_info{};
    staging_alloc_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                               VMA_ALLOCATION_CREATE_MAPPED_BIT;
    staging_alloc_info.usage = VMA_MEMORY_USAGE_AUTO;

    if (vmaCreateBuffer(ctx.allocator, &staging_buffer_info, &staging_alloc_info,
                        &staging_buffer, &staging_allocation, &staging_info) != VK_SUCCESS) {
        std::cerr << "Failed to create mesh staging buffer\n";
        return false;
    }

    std::memcpy(staging_info.pMappedData, vertices.data(), vertex_size);
    std::memcpy(static_cast<std::byte*>(staging_info.pMappedData) + vertex_size,
                indices.data(), index_size);
    vmaFlushAllocation(ctx.allocator, staging_allocation, 0, VK_WHOLE_SIZE);

    if (!createDeviceBuffer(vertex_size,
                            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            mesh.vertex_buffer, mesh.vertex_allocation) ||
        !createDeviceBuffer(index_size,
                            VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            mesh.index_buffer, mesh.index_allocation)) {
        std::cerr << "Failed to create device-local mesh buffers\n";
        return false;
    }

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (!beginSingleTimeCommands(cmd)) {
        return false;
    }

    VkBufferCopy vertex_copy{};
    vertex_copy.size = vertex_size;
    vkCmdCopyBuffer(cmd, staging_buffer, mesh.vertex_buffer, 1, &vertex_copy);

    VkBufferCopy index_copy{};
    index_copy.srcOffset = vertex_size;
    index_copy.dstOffset = 0;
    index_copy.size = index_size;
    vkCmdCopyBuffer(cmd, staging_buffer, mesh.index_buffer, 1, &index_copy);

    endSingleTimeCommands(cmd);

    vmaDestroyBuffer(ctx.allocator, staging_buffer, staging_allocation);

    mesh.index_count = static_cast<uint32_t>(indices.size());
    return true;
}

bool createTextureFromPixels(const unsigned char* pixels, uint32_t width, uint32_t height,
                             VkSamplerAddressMode address_mode, Texture& texture) {
    auto& ctx = graphics::internal::context;

    // Полная цепочка мип-уровней: без неё сильно наклонные грани куба мерцают
    uint32_t mip_levels = 1;
    for (uint32_t size = std::max(width, height); size > 1; size >>= 1) {
        ++mip_levels;
    }

    const VkDeviceSize image_size = static_cast<VkDeviceSize>(width) * height * 4;

    VkImageCreateInfo image_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = TEXTURE_FORMAT,
        .extent = {width, height, 1},
        .mipLevels = mip_levels,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                 VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};

    VmaAllocationCreateInfo image_alloc_info{};
    image_alloc_info.usage = VMA_MEMORY_USAGE_AUTO;

    if (vmaCreateImage(ctx.allocator, &image_info, &image_alloc_info,
                       &texture.image, &texture.allocation, nullptr) != VK_SUCCESS) {
        std::cerr << "Failed to create VkImage for texture\n";
        return false;
    }

    VkBuffer staging_buffer = VK_NULL_HANDLE;
    VmaAllocation staging_allocation = VK_NULL_HANDLE;
    VmaAllocationInfo staging_info{};

    VkBufferCreateInfo staging_buffer_info{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = image_size,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE};

    VmaAllocationCreateInfo staging_alloc_info{};
    staging_alloc_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                               VMA_ALLOCATION_CREATE_MAPPED_BIT;
    staging_alloc_info.usage = VMA_MEMORY_USAGE_AUTO;

    if (vmaCreateBuffer(ctx.allocator, &staging_buffer_info, &staging_alloc_info,
                        &staging_buffer, &staging_allocation, &staging_info) != VK_SUCCESS) {
        std::cerr << "Failed to create texture staging buffer\n";
        return false;
    }

    std::memcpy(staging_info.pMappedData, pixels, static_cast<size_t>(image_size));
    vmaFlushAllocation(ctx.allocator, staging_allocation, 0, VK_WHOLE_SIZE);

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (!beginSingleTimeCommands(cmd)) {
        return false;
    }

    VkImageMemoryBarrier barrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = texture.image,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mip_levels, 0, 1}};

    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                         1, &barrier);

    VkBufferImageCopy copy_region{
        .bufferOffset = 0,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .imageOffset = {0, 0, 0},
        .imageExtent = {width, height, 1}};

    vkCmdCopyBufferToImage(cmd, staging_buffer, texture.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy_region);

    // Генерация мип-уровней: каждый следующий — уменьшенная вдвое копия
    // предыдущего
    VkImageMemoryBarrier mip_barrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = 0,
        .dstAccessMask = 0,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = texture.image,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};

    int32_t mip_width = static_cast<int32_t>(width);
    int32_t mip_height = static_cast<int32_t>(height);

    for (uint32_t level = 1; level < mip_levels; ++level) {
        mip_barrier.subresourceRange.baseMipLevel = level - 1;
        mip_barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        mip_barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        mip_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mip_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;

        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                             1, &mip_barrier);

        VkImageBlit blit{};
        blit.srcOffsets[0] = {0, 0, 0};
        blit.srcOffsets[1] = {mip_width, mip_height, 1};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level - 1, 0, 1};
        blit.dstOffsets[0] = {0, 0, 0};
        blit.dstOffsets[1] = {std::max(mip_width / 2, 1), std::max(mip_height / 2, 1), 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1};

        vkCmdBlitImage(cmd, texture.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       texture.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       1, &blit, VK_FILTER_LINEAR);

        // Готовый уровень сразу переводим в состояние «только чтение».
        mip_barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        mip_barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        mip_barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        mip_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &mip_barrier);

        mip_width = std::max(mip_width / 2, 1);
        mip_height = std::max(mip_height / 2, 1);
    }

    // Последний уровень цикл не успевает перевести
    mip_barrier.subresourceRange.baseMipLevel = mip_levels - 1;
    mip_barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    mip_barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    mip_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mip_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr,
                         1, &mip_barrier);

    endSingleTimeCommands(cmd);

    vmaDestroyBuffer(ctx.allocator, staging_buffer, staging_allocation);

    VkImageViewCreateInfo view_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = texture.image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = TEXTURE_FORMAT,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mip_levels, 0, 1}};

    if (vkCreateImageView(ctx.device, &view_info, nullptr, &texture.view) != VK_SUCCESS) {
        std::cerr << "Failed to create texture image view\n";
        return false;
    }

    // Анизотропия сохраняет чёткость на наклонных гранях куба.
    VkPhysicalDeviceFeatures supported_features{};
    vkGetPhysicalDeviceFeatures(ctx.physical_device, &supported_features);
    VkPhysicalDeviceProperties device_properties{};
    vkGetPhysicalDeviceProperties(ctx.physical_device, &device_properties);

    const bool anisotropy_supported = supported_features.samplerAnisotropy == VK_TRUE;
    const float max_anisotropy =
        anisotropy_supported
            ? std::min(16.0f, device_properties.limits.maxSamplerAnisotropy)
            : 1.0f;

    VkSamplerCreateInfo sampler_info{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
        .addressModeU = address_mode,
        .addressModeV = address_mode,
        .addressModeW = address_mode,
        .mipLodBias = 0.0f,
        .anisotropyEnable = anisotropy_supported ? VK_TRUE : VK_FALSE,
        .maxAnisotropy = max_anisotropy,
        .compareEnable = VK_FALSE,
        .compareOp = VK_COMPARE_OP_ALWAYS,
        .minLod = 0.0f,
        .maxLod = static_cast<float>(mip_levels) - 1.0f,
        .borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK,
        .unnormalizedCoordinates = VK_FALSE};

    if (vkCreateSampler(ctx.device, &sampler_info, nullptr, &texture.sampler) != VK_SUCCESS) {
        std::cerr << "Failed to create texture sampler\n";
        return false;
    }

    texture.width = width;
    texture.height = height;
    return true;
}

bool loadTextureFromFile(const char* file_name, VkSamplerAddressMode address_mode,
                         Texture& texture) {
    const std::string path = resolveAssetPath(file_name);

    int width = 0;
    int height = 0;
    int channels = 0;
    stbi_uc* pixels = stbi_load(path.c_str(), &width, &height, &channels, STBI_rgb_alpha);
    if (pixels == nullptr) {
        std::cerr << "Failed to load texture: " << path << " (" << stbi_failure_reason() << ")\n";
        return false;
    }

    const bool ok = createTextureFromPixels(pixels, static_cast<uint32_t>(width),
                                            static_cast<uint32_t>(height),
                                            address_mode, texture);
    stbi_image_free(pixels);

    if (ok) {
        std::cout << "Loaded texture " << path << " (" << width << "x" << height << ")\n";
    }
    return ok;
}

bool createSolidTexture(unsigned char r, unsigned char g, unsigned char b, unsigned char a,
                        Texture& texture) {
    const unsigned char pixels[4] = {r, g, b, a};
    return createTextureFromPixels(pixels, 1, 1, VK_SAMPLER_ADDRESS_MODE_REPEAT, texture);
}

// Карта бликов строится из альбедо: чем ярче тексель, тем сильнее он блестит.
// Так блики появляются на гребнях волн и трещинах льда, а тёмная вода остаётся
// матовой. Файл на диск не пишется — маска сразу уходит в VRAM.
bool createSpecularMaskFromFile(const char* file_name, Texture& texture) {
    const std::string path = resolveAssetPath(file_name);

    int width = 0;
    int height = 0;
    int channels = 0;
    stbi_uc* source = stbi_load(path.c_str(), &width, &height, &channels, STBI_rgb_alpha);
    if (source == nullptr) {
        std::cerr << "Failed to load specular mask source: " << path << " ("
                  << stbi_failure_reason() << ")\n";
        return false;
    }

    std::vector<unsigned char> mask(static_cast<size_t>(width) * height * 4);
    for (size_t i = 0; i < static_cast<size_t>(width) * height; ++i) {
        const float r = static_cast<float>(source[i * 4 + 0]) / 255.0f;
        const float g = static_cast<float>(source[i * 4 + 1]) / 255.0f;
        const float b = static_cast<float>(source[i * 4 + 2]) / 255.0f;
        const float luminance = 0.299f * r + 0.587f * g + 0.114f * b;

        // Плавный порог: тёмные участки — 0, яркие — 1
        float value = (luminance - 0.05f) / (0.55f - 0.05f);
        value = std::clamp(value, 0.0f, 1.0f);
        value = value * value * (3.0f - 2.0f * value);
        value = 0.15f + 0.85f * value; // лёгкий базовый блеск на воде + яркий на волнах/льду

        const auto level = static_cast<unsigned char>(value * 255.0f);
        mask[i * 4 + 0] = level;
        mask[i * 4 + 1] = level;
        mask[i * 4 + 2] = level;
        mask[i * 4 + 3] = 255;
    }

    stbi_image_free(source);

    const bool ok = createTextureFromPixels(mask.data(), static_cast<uint32_t>(width),
                                            static_cast<uint32_t>(height),
                                            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, texture);
    if (ok) {
        std::cout << "Generated specular mask from " << path << " (" << width << "x"
                  << height << ")\n";
    }
    return ok;
}

// ============================================================================
// Инициализация
// ============================================================================

bool initialize() {
    auto& ctx = graphics::internal::context;
    VkDevice device = ctx.device;

    // Служебные объекты для одноразовых команд (staging)
    VkCommandPoolCreateInfo transfer_pool_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
        .queueFamilyIndex = ctx.graphics_queue_index};

    if (vkCreateCommandPool(device, &transfer_pool_info, nullptr,
                            &vk_transfer_command_pool) != VK_SUCCESS) {
        std::cerr << "Failed to create transfer command pool\n";
        return false;
    }

    VkFenceCreateInfo transfer_fence_info{
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (vkCreateFence(device, &transfer_fence_info, nullptr,
                      &vk_transfer_fence) != VK_SUCCESS) {
        std::cerr << "Failed to create transfer fence\n";
        return false;
    }

    // Геометрия: UV, позиции и нормали генерируются процедурно 
    {
        std::vector<Vertex> cube_vertices;
        std::vector<uint32_t> cube_indices;
        buildCubeGeometry(cube_vertices, cube_indices);
        if (!createMesh(cube_vertices, cube_indices, cube_mesh)) {
            return false;
        }

        std::vector<Vertex> cone_vertices;
        std::vector<uint32_t> cone_indices;
        buildSpotConeGeometry(cone_vertices, cone_indices);
        if (!createMesh(cone_vertices, cone_indices, spot_cone_mesh)) {
            return false;
        }

        std::vector<Vertex> floor_vertices;
        std::vector<uint32_t> floor_indices;
        buildPlaneGeometry(floor_vertices, floor_indices);
        if (!createMesh(floor_vertices, floor_indices, floor_mesh)) {
            return false;
        }

        std::vector<Vertex> wall_vertices;
        std::vector<uint32_t> wall_indices;
        buildWallGeometry(wall_vertices, wall_indices);
        if (!createMesh(wall_vertices, wall_indices, wall_mesh)) {
            return false;
        }
    }

    // Текстуры: файлы читаются сторонней библиотекой stb_image 
    textures.resize(TEXTURE_COUNT);

    if (!loadTextureFromFile("textures/baical.png",
                             VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                             textures[TEX_BAICAL])) {
        createSolidTexture(255, 0, 255, 255, textures[TEX_BAICAL]);
    }
    if (!loadTextureFromFile("textures/ocean.png",
                             VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                             textures[TEX_OCEAN])) {
        createSolidTexture(255, 0, 255, 255, textures[TEX_OCEAN]);
    }
    if (!loadTextureFromFile("textures/stars.png",
                             VK_SAMPLER_ADDRESS_MODE_REPEAT,
                             textures[TEX_STARS])) {
        createSolidTexture(255, 0, 255, 255, textures[TEX_STARS]);
    }
    if (!createSpecularMaskFromFile("textures/baical.png", textures[TEX_SPECULAR_BAICAL])) {
        createSolidTexture(0, 0, 0, 255, textures[TEX_SPECULAR_BAICAL]);
    }
    if (!createSpecularMaskFromFile("textures/ocean.png", textures[TEX_SPECULAR_OCEAN])) {
        createSolidTexture(0, 0, 0, 255, textures[TEX_SPECULAR_OCEAN]);
    }
    if (!createSpecularMaskFromFile("textures/stars.png", textures[TEX_SPECULAR_STARS])) {
        createSolidTexture(0, 0, 0, 255, textures[TEX_SPECULAR_STARS]);
    }
    // Пол: шахматная текстура, чтобы тени читались на поверхности.
    if (!loadTextureFromFile("textures/checker.png",
                             VK_SAMPLER_ADDRESS_MODE_REPEAT,
                             textures[TEX_FLOOR])) {
        createSolidTexture(180, 180, 180, 255, textures[TEX_FLOOR]);
    }
    // Белая заглушка 1x1 — «нет изображения»: цвет задаётся оттенком материала.
    if (!createSolidTexture(255, 255, 255, 255, textures[TEX_WHITE])) {
        return false;
    }
    // Чёрная заглушка 1x1 для материалов без карт бликов/свечения.
    if (!createSolidTexture(0, 0, 0, 255, textures[TEX_BLACK])) {
        return false;
    }

    // Материалы: по одному набору дескрипторов на материал 
    materials.assign(MATERIAL_COUNT, Material{});

    auto setup_material = [](Material& material, int slot, int albedo, int specular,
                             int emissive, float shininess, float specular_strength,
                             float emissive_strength) {
        material.name = MATERIAL_NAMES[slot];
        material.albedo_texture = albedo;
        material.specular_texture = specular;
        material.emissive_texture = emissive;
        material.tint = glm::vec3(1.0f);
        material.specular_color = glm::vec3(1.0f);
        material.shininess = shininess;
        material.specular_strength = specular_strength;
        material.emissive_strength = emissive_strength;
    };

    setup_material(materials[MAT_BAICAL], MAT_BAICAL, TEX_BAICAL, TEX_SPECULAR_BAICAL, -1,
                   32.0f, 2.5f, 0.0f);
    setup_material(materials[MAT_OCEAN], MAT_OCEAN, TEX_OCEAN, TEX_SPECULAR_OCEAN, -1,
                   32.0f, 2.5f, 0.0f);
    setup_material(materials[MAT_STARS], MAT_STARS, TEX_STARS, TEX_SPECULAR_STARS, TEX_STARS,
                   128.0f, 1.2f, 3.0f);
    setup_material(materials[MAT_SOLID], MAT_SOLID, TEX_WHITE, TEX_WHITE, -1,
                   64.0f, 1.0f, 0.0f);
    // «Без текстуры»: белая 1x1, цвет берётся из оттенка материала.
    materials[MAT_SOLID].tint = glm::vec3(0.45f, 0.68f, 0.92f);

    // Пол: матовая поверхность (чёрная specular-заглушка), чтобы тени
    // не размывались яркими бликами.
    setup_material(materials[MAT_FLOOR], MAT_FLOOR, TEX_FLOOR, TEX_BLACK, -1,
                   16.0f, 0.0f, 0.0f);

    // Объекты сцены: два куба и пол
    scene_objects.clear();

    {
        SceneObject main_cube{};
        main_cube.material = MAT_STARS;
        // Куб висит над полом. При повороте 40.5° по X и Y его нижняя точка
        // опускается примерно на 1.06 от центра, поэтому центр поднят до 1.25.
        main_cube.position = glm::vec3(-0.5f, 1.25f, -0.9f);
        main_cube.rotation_deg = glm::vec3(40.5f, 40.5f, 0.0f);
        main_cube.scale = glm::vec3(1.5f, 1.5f, 1.5f);
        main_cube.fancy_sampling = true;
        main_cube.sampling_mode = SAMPLING_VORTEX;
        main_cube.sampling_strength = 2.0f;
        main_cube.sampling_tint = glm::vec3(1.0f, 1.0f, 1.0f);
        scene_objects.push_back(main_cube);
    }

    {
        SceneObject small_cube{};
        small_cube.material = MAT_OCEAN;
        small_cube.position = glm::vec3(0.75f, 0.31f, 1.70f);
        small_cube.rotation_deg = glm::vec3(0.0f, 25.0f, 0.0f);
        small_cube.scale = glm::vec3(0.62f, 0.62f, 0.62f);
        scene_objects.push_back(small_cube);
    }

    {
        SceneObject floor{};
        floor.mesh = MESH_FLOOR;
        floor.material = MAT_FLOOR;
        floor.position = glm::vec3(0.0f);
        floor.rotation_deg = glm::vec3(0.0f);
        floor.scale = glm::vec3(1.0f);
        scene_objects.push_back(floor);
    }

    {
        // Задняя стенка: 12x12, стоит на полу (центр на высоте 6) позади кубов.
        SceneObject wall{};
        wall.mesh = MESH_WALL;
        wall.material = MAT_FLOOR;
        wall.position = glm::vec3(0.0f, 6.0f, -3.5f);
        wall.rotation_deg = glm::vec3(0.0f);
        wall.scale = glm::vec3(1.0f);
        scene_objects.push_back(wall);
    }

    // Источники света по умолчанию: прожектор 
    {
        SpotLight spot{};
        spot.position = glm::vec4(-2.3f, 2.0f, 1.3f, 1.0f);
        spot.direction = glm::vec4(1.0f, -0.5f, -1.0f, 0.0f);
        spot.color = glm::vec4(1.0f, 0.97f, 0.9f, 4.0f);
        spot.atten = glm::vec4(1.0f, 0.09f, 0.032f, 0.0f);
        spot.angles = glm::vec4(glm::cos(glm::radians(15.0f)),
                                glm::cos(glm::radians(28.0f)), 0.0f, 0.0f);
        spot_lights.push_back(spot);
    }

    // ЛР4: карты теней. Формат D32_SFLOAT выбран отдельно от основного
    // depth-буфера, потому что он гарантированно сэмплируется.
    if (!createShadowImage(SHADOW_MAP_SIZE, vk_shadow_image,
                           vk_shadow_allocation, vk_shadow_view)) {
        return false;
    }
    if (!createShadowImage(SHADOW_MAP_SIZE, vk_spot_shadow_image,
                           vk_spot_shadow_allocation, vk_spot_shadow_view)) {
        return false;
    }

    VkSamplerCreateInfo shadow_sampler_info{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .mipLodBias = 0.0f,
        .anisotropyEnable = VK_FALSE,
        .maxAnisotropy = 1.0f,
        .compareEnable = VK_TRUE,
        .compareOp = VK_COMPARE_OP_LESS,
        .minLod = 0.0f,
        .maxLod = 0.0f,
        .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
        .unnormalizedCoordinates = VK_FALSE};

    if (vkCreateSampler(device, &shadow_sampler_info, nullptr,
                        &vk_shadow_sampler) != VK_SUCCESS) {
        std::cerr << "Failed to create shadow sampler\n";
        return false;
    }

    // Сразу переводим карты в состояние «только чтение», чтобы первый кадр
    // не отличался от последующих.
    {
        VkCommandBuffer setup_cmd = VK_NULL_HANDLE;
        if (!beginSingleTimeCommands(setup_cmd)) {
            return false;
        }

        transitionImageLayout(setup_cmd, vk_shadow_image,
                              VK_IMAGE_LAYOUT_UNDEFINED,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                              0, VK_ACCESS_SHADER_READ_BIT,
                              VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                              VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        transitionImageLayout(setup_cmd, vk_spot_shadow_image,
                              VK_IMAGE_LAYOUT_UNDEFINED,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                              0, VK_ACCESS_SHADER_READ_BIT,
                              VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                              VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);

        endSingleTimeCommands(setup_cmd);
    }

    // Uniform-буферы 
    VmaAllocationCreateInfo mapped_alloc_info{};
    mapped_alloc_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                              VMA_ALLOCATION_CREATE_MAPPED_BIT;
    mapped_alloc_info.usage = VMA_MEMORY_USAGE_AUTO;

    {
        VkBufferCreateInfo scene_buffer_info{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = sizeof(SceneUniforms),
            .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE};

        VmaAllocationInfo scene_alloc{};
        if (vmaCreateBuffer(ctx.allocator, &scene_buffer_info, &mapped_alloc_info,
                            &vk_scene_buffer, &vk_scene_buffer_allocation,
                            &scene_alloc) != VK_SUCCESS) {
            std::cerr << "Failed to create scene uniform buffer\n";
            return false;
        }
        vk_scene_buffer_memory = scene_alloc.pMappedData;
    }

    {
        // Один буфер на массив структур ModelUniforms. Шаг между элементами
        // обязан быть кратен minUniformBufferOffsetAlignment.
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(ctx.physical_device, &properties);

        const VkDeviceSize alignment =
            std::max<VkDeviceSize>(properties.limits.minUniformBufferOffsetAlignment, 1);
        vk_model_stride = alignUp(sizeof(ModelUniforms), alignment);

        VkBufferCreateInfo model_buffer_info{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = vk_model_stride * MAX_MODELS,
            .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE};

        VmaAllocationInfo model_alloc{};
        if (vmaCreateBuffer(ctx.allocator, &model_buffer_info, &mapped_alloc_info,
                            &vk_model_buffer, &vk_model_buffer_allocation,
                            &model_alloc) != VK_SUCCESS) {
            std::cerr << "Failed to create dynamic model uniform buffer\n";
            return false;
        }
        vk_model_buffer_memory = model_alloc.pMappedData;
    }

    {
        VkBufferCreateInfo point_buffer_info{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = sizeof(PointLight) * MAX_LIGHTS,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE};

        VmaAllocationInfo point_alloc{};
        if (vmaCreateBuffer(ctx.allocator, &point_buffer_info, &mapped_alloc_info,
                            &vk_point_light_buffer, &vk_point_light_allocation,
                            &point_alloc) != VK_SUCCESS) {
            std::cerr << "Failed to create point light storage buffer\n";
            return false;
        }
        vk_point_light_memory = point_alloc.pMappedData;

        VkBufferCreateInfo spot_buffer_info{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = sizeof(SpotLight) * MAX_LIGHTS,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE};

        VmaAllocationInfo spot_alloc{};
        if (vmaCreateBuffer(ctx.allocator, &spot_buffer_info, &mapped_alloc_info,
                            &vk_spot_light_buffer, &vk_spot_light_allocation,
                            &spot_alloc) != VK_SUCCESS) {
            std::cerr << "Failed to create spot light storage buffer\n";
            return false;
        }
        vk_spot_light_memory = spot_alloc.pMappedData;
    }

    // Макеты дескрипторов 
    VkDescriptorSetLayoutBinding scene_bindings[5] = {
        {.binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT},
        {.binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT},
        {.binding = 2,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT},
        {.binding = 3,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT},
        {.binding = 4,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT}};

    VkDescriptorSetLayoutCreateInfo scene_layout_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 5,
        .pBindings = scene_bindings};

    if (vkCreateDescriptorSetLayout(device, &scene_layout_info, nullptr,
                                    &vk_layout_scene) != VK_SUCCESS) {
        std::cerr << "Failed to create scene descriptor set layout\n";
        return false;
    }

    // set = 1: динамический UBO + albedo/specular/emissive текстуры.
    VkDescriptorSetLayoutBinding material_bindings[4] = {
        {.binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT},
        {.binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT},
        {.binding = 2,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT},
        {.binding = 3,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT}};

    VkDescriptorSetLayoutCreateInfo material_layout_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 4,
        .pBindings = material_bindings};

    if (vkCreateDescriptorSetLayout(device, &material_layout_info, nullptr,
                                    &vk_layout_material) != VK_SUCCESS) {
        std::cerr << "Failed to create material descriptor set layout\n";
        return false;
    }

    // Пул и наборы дескрипторов 
    VkDescriptorPoolSize pool_sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, MATERIAL_COUNT},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, MATERIAL_COUNT * 3 + 2}};

    VkDescriptorPoolCreateInfo pool_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = MATERIAL_COUNT + 1,
        .poolSizeCount = 4,
        .pPoolSizes = pool_sizes};

    if (vkCreateDescriptorPool(device, &pool_info, nullptr, &vk_descriptor_pool) != VK_SUCCESS) {
        std::cerr << "Failed to create descriptor pool\n";
        return false;
    }

    VkDescriptorSetAllocateInfo scene_set_alloc{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = vk_descriptor_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &vk_layout_scene};

    if (vkAllocateDescriptorSets(device, &scene_set_alloc, &vk_set_scene) != VK_SUCCESS) {
        std::cerr << "Failed to allocate scene descriptor set\n";
        return false;
    }

    {
        std::vector<VkDescriptorSetLayout> layouts(MATERIAL_COUNT, vk_layout_material);
        std::vector<VkDescriptorSet> sets(MATERIAL_COUNT, VK_NULL_HANDLE);

        VkDescriptorSetAllocateInfo material_set_alloc{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = vk_descriptor_pool,
            .descriptorSetCount = MATERIAL_COUNT,
            .pSetLayouts = layouts.data()};

        if (vkAllocateDescriptorSets(device, &material_set_alloc, sets.data()) != VK_SUCCESS) {
            std::cerr << "Failed to allocate material descriptor sets\n";
            return false;
        }

        for (int i = 0; i < MATERIAL_COUNT; ++i) {
            materials[i].descriptor_set = sets[i];
        }
    }

    // Запись дескрипторов 
    VkDescriptorBufferInfo scene_buf_info{
        .buffer = vk_scene_buffer, .offset = 0, .range = sizeof(SceneUniforms)};
    VkDescriptorBufferInfo point_light_buf_info{
        .buffer = vk_point_light_buffer, .offset = 0,
        .range = sizeof(PointLight) * MAX_LIGHTS};
    VkDescriptorBufferInfo spot_light_buf_info{
        .buffer = vk_spot_light_buffer, .offset = 0,
        .range = sizeof(SpotLight) * MAX_LIGHTS};

    VkDescriptorImageInfo sun_shadow_info{
        .sampler = vk_shadow_sampler,
        .imageView = vk_shadow_view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo spot_shadow_info{
        .sampler = vk_shadow_sampler,
        .imageView = vk_spot_shadow_view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    VkWriteDescriptorSet scene_writes[5] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = vk_set_scene,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .pBufferInfo = &scene_buf_info},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = vk_set_scene,
         .dstBinding = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &point_light_buf_info},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = vk_set_scene,
         .dstBinding = 2,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &spot_light_buf_info},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = vk_set_scene,
         .dstBinding = 3,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .pImageInfo = &sun_shadow_info},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = vk_set_scene,
         .dstBinding = 4,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .pImageInfo = &spot_shadow_info}};

    vkUpdateDescriptorSets(device, 5, scene_writes, 0, nullptr);

    {
        VkDescriptorBufferInfo model_buf_info{
            .buffer = vk_model_buffer, .offset = 0, .range = sizeof(ModelUniforms)};

        auto texture_at = [](int index) -> const Texture& {
            const bool valid = index >= 0 && index < TEXTURE_COUNT;
            return textures[valid ? index : TEX_BLACK];
        };

        for (int i = 0; i < MATERIAL_COUNT; ++i) {
            const Material& material = materials[i];
            const Texture& albedo = texture_at(material.albedo_texture);
            const Texture& specular = texture_at(material.specular_texture);
            const Texture& emissive = texture_at(material.emissive_texture);

            VkDescriptorImageInfo albedo_info{
                .sampler = albedo.sampler,
                .imageView = albedo.view,
                .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo specular_info{
                .sampler = specular.sampler,
                .imageView = specular.view,
                .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo emissive_info{
                .sampler = emissive.sampler,
                .imageView = emissive.view,
                .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

            VkWriteDescriptorSet writes[4] = {
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                 .dstSet = material.descriptor_set,
                 .dstBinding = 0,
                 .descriptorCount = 1,
                 .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
                 .pBufferInfo = &model_buf_info},
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                 .dstSet = material.descriptor_set,
                 .dstBinding = 1,
                 .descriptorCount = 1,
                 .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                 .pImageInfo = &albedo_info},
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                 .dstSet = material.descriptor_set,
                 .dstBinding = 2,
                 .descriptorCount = 1,
                 .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                 .pImageInfo = &specular_info},
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                 .dstSet = material.descriptor_set,
                 .dstBinding = 3,
                 .descriptorCount = 1,
                 .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                 .pImageInfo = &emissive_info}};

            vkUpdateDescriptorSets(device, 4, writes, 0, nullptr);
        }
    }

    // Основной графический конвейер 
    VkShaderModule vert_module = loadShaderModule("shaders/shader.vert.spv", device);
    VkShaderModule frag_module = loadShaderModule("shaders/shader.frag.spv", device);

    if (vert_module == VK_NULL_HANDLE || frag_module == VK_NULL_HANDLE) {
        std::cerr << "Failed to load shader modules. Compile shaders/shader.vert and shader.frag\n";
        return false;
    }

    VkPipelineShaderStageCreateInfo stage_infos[2] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = vert_module,
         .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = frag_module,
         .pName = "main"}};

    VkVertexInputBindingDescription vertex_bindings[] = {
        {.binding = 0,
         .stride = sizeof(Vertex),
         .inputRate = VK_VERTEX_INPUT_RATE_VERTEX}};

    VkVertexInputAttributeDescription vertex_attributes[] = {
        {.location = 0,
         .binding = 0,
         .format = VK_FORMAT_R32G32B32_SFLOAT,
         .offset = static_cast<uint32_t>(offsetof(Vertex, position))},
        {.location = 1,
         .binding = 0,
         .format = VK_FORMAT_R32G32B32_SFLOAT,
         .offset = static_cast<uint32_t>(offsetof(Vertex, normal))},
        {.location = 2,
         .binding = 0,
         .format = VK_FORMAT_R32G32_SFLOAT,
         .offset = static_cast<uint32_t>(offsetof(Vertex, uv))}};

    VkPipelineVertexInputStateCreateInfo vertex_input_state{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = vertex_bindings,
        .vertexAttributeDescriptionCount = 3,
        .pVertexAttributeDescriptions = vertex_attributes};

    VkPipelineInputAssemblyStateCreateInfo assembly_state_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};

    VkPipelineViewportStateCreateInfo viewport_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .scissorCount = 1};

    VkPipelineRasterizationStateCreateInfo raster_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_CLOCKWISE,
        .lineWidth = 1.0f};

    VkPipelineMultisampleStateCreateInfo sample_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};

    VkPipelineDepthStencilStateCreateInfo depth_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = VK_TRUE,
        .depthCompareOp = VK_COMPARE_OP_LESS};

    VkPipelineColorBlendAttachmentState attachment_info{
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT};

    VkPipelineColorBlendStateCreateInfo blend_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &attachment_info};

    const VkDynamicState dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT,
                                             VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic_state{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 2,
        .pDynamicStates = dynamic_states};

    VkDescriptorSetLayout set_layouts[] = {vk_layout_scene, vk_layout_material};

    // Push-константы нетривиального сэмплирования — только фрагментный шейдер.
    VkPushConstantRange sampling_push_range{
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0,
        .size = sizeof(SamplingPushConstants)};

    VkPipelineLayoutCreateInfo layout_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 2,
        .pSetLayouts = set_layouts,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &sampling_push_range};

    if (vkCreatePipelineLayout(device, &layout_info, nullptr, &vk_pipeline_layout) != VK_SUCCESS) {
        std::cerr << "Failed to create main pipeline layout\n";
        return false;
    }

    VkGraphicsPipelineCreateInfo pipeline_create_info{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2,
        .pStages = stage_infos,
        .pVertexInputState = &vertex_input_state,
        .pInputAssemblyState = &assembly_state_info,
        .pViewportState = &viewport_info,
        .pRasterizationState = &raster_info,
        .pMultisampleState = &sample_info,
        .pDepthStencilState = &depth_info,
        .pColorBlendState = &blend_info,
        .pDynamicState = &dynamic_state,
        .layout = vk_pipeline_layout,
        .renderPass = ctx.render_pass,
        .subpass = 0};

    if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pipeline_create_info,
                                  nullptr, &vk_pipeline) != VK_SUCCESS) {
        std::cerr << "Failed to create main graphics pipeline\n";
        return false;
    }

    vkDestroyShaderModule(device, vert_module, nullptr);
    vkDestroyShaderModule(device, frag_module, nullptr);

    // ЛР4: depth-only конвейер для карты теней.
    // формат глубины задаётся через VkPipelineRenderingCreateInfo.
    {
        VkShaderModule shadow_vert =
            loadShaderModule("shaders/shadow.vert.spv", device);
        if (shadow_vert == VK_NULL_HANDLE) {
            std::cerr << "Failed to load shaders/shadow.vert.spv\n";
            return false;
        }

        VkPipelineShaderStageCreateInfo shadow_stage{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = shadow_vert,
            .pName = "main"};

        VkVertexInputBindingDescription shadow_binding{
            .binding = 0,
            .stride = sizeof(Vertex),
            .inputRate = VK_VERTEX_INPUT_RATE_VERTEX};

        VkVertexInputAttributeDescription shadow_attribute{
            .location = 0,
            .binding = 0,
            .format = VK_FORMAT_R32G32B32_SFLOAT,
            .offset = static_cast<uint32_t>(offsetof(Vertex, position))};

        VkPipelineVertexInputStateCreateInfo shadow_vertex_input{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            .vertexBindingDescriptionCount = 1,
            .pVertexBindingDescriptions = &shadow_binding,
            .vertexAttributeDescriptionCount = 1,
            .pVertexAttributeDescriptions = &shadow_attribute};

        VkPipelineInputAssemblyStateCreateInfo shadow_assembly{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};

        VkPipelineViewportStateCreateInfo shadow_viewport{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            .viewportCount = 1,
            .scissorCount = 1};

        VkPipelineRasterizationStateCreateInfo shadow_raster{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .polygonMode = VK_POLYGON_MODE_FILL,
            .cullMode = VK_CULL_MODE_NONE,
            .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
            .depthBiasEnable = VK_FALSE,
            .lineWidth = 1.0f};

        VkPipelineMultisampleStateCreateInfo shadow_multisample{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};

        VkPipelineDepthStencilStateCreateInfo shadow_depth{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
            .depthTestEnable = VK_TRUE,
            .depthWriteEnable = VK_TRUE,
            .depthCompareOp = VK_COMPARE_OP_LESS};

        VkPipelineColorBlendStateCreateInfo shadow_blend{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            .attachmentCount = 0,
            .pAttachments = nullptr};

        const VkDynamicState shadow_dynamic_states[] = {
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR};

        VkPipelineDynamicStateCreateInfo shadow_dynamic{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
            .dynamicStateCount = 2,
            .pDynamicStates = shadow_dynamic_states};

        VkPushConstantRange shadow_push_range{
            .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
            .offset = 0,
            .size = sizeof(ShadowPushConstants)};

        VkPipelineLayoutCreateInfo shadow_layout_info{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 0,
            .pSetLayouts = nullptr,
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = &shadow_push_range};

        if (vkCreatePipelineLayout(device, &shadow_layout_info, nullptr,
                                   &vk_shadow_pipeline_layout) != VK_SUCCESS) {
            std::cerr << "Failed to create shadow pipeline layout\n";
            vkDestroyShaderModule(device, shadow_vert, nullptr);
            return false;
        }

        VkPipelineRenderingCreateInfo shadow_rendering_info{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
            .colorAttachmentCount = 0,
            .pColorAttachmentFormats = nullptr,
            .depthAttachmentFormat = VK_FORMAT_D32_SFLOAT,
            .stencilAttachmentFormat = VK_FORMAT_UNDEFINED};

        VkGraphicsPipelineCreateInfo shadow_pipeline_info{
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .pNext = &shadow_rendering_info,
            .stageCount = 1,
            .pStages = &shadow_stage,
            .pVertexInputState = &shadow_vertex_input,
            .pInputAssemblyState = &shadow_assembly,
            .pViewportState = &shadow_viewport,
            .pRasterizationState = &shadow_raster,
            .pMultisampleState = &shadow_multisample,
            .pDepthStencilState = &shadow_depth,
            .pColorBlendState = &shadow_blend,
            .pDynamicState = &shadow_dynamic,
            .layout = vk_shadow_pipeline_layout,
            .renderPass = VK_NULL_HANDLE,
            .subpass = 0};

        if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1,
                                      &shadow_pipeline_info, nullptr,
                                      &vk_shadow_pipeline) != VK_SUCCESS) {
            std::cerr << "Failed to create shadow pipeline\n";
            vkDestroyShaderModule(device, shadow_vert, nullptr);
            return false;
        }

        vkDestroyShaderModule(device, shadow_vert, nullptr);
    }

    // Вспомогательный конвейер маркеров ламп 
    VkShaderModule marker_vert = loadShaderModule("shaders/marker.vert.spv", device);
    VkShaderModule marker_frag = loadShaderModule("shaders/marker.frag.spv", device);

    if (marker_vert != VK_NULL_HANDLE && marker_frag != VK_NULL_HANDLE) {
        VkPipelineShaderStageCreateInfo marker_stages[2] = {
            {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
             .stage = VK_SHADER_STAGE_VERTEX_BIT,
             .module = marker_vert,
             .pName = "main"},
            {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
             .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
             .module = marker_frag,
             .pName = "main"}};

        VkPushConstantRange marker_push_range{
            .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            .offset = 0,
            .size = sizeof(MarkerPushConstants)};

        VkDescriptorSetLayout marker_layouts[] = {vk_layout_scene};

        VkPipelineLayoutCreateInfo marker_layout_info{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1,
            .pSetLayouts = marker_layouts,
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = &marker_push_range};

        vkCreatePipelineLayout(device, &marker_layout_info, nullptr,
                               &vk_marker_pipeline_layout);

        VkVertexInputAttributeDescription marker_attribute{
            .location = 0,
            .binding = 0,
            .format = VK_FORMAT_R32G32B32_SFLOAT,
            .offset = static_cast<uint32_t>(offsetof(Vertex, position))};

        VkPipelineVertexInputStateCreateInfo marker_vertex_input{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            .vertexBindingDescriptionCount = 1,
            .pVertexBindingDescriptions = vertex_bindings,
            .vertexAttributeDescriptionCount = 1,
            .pVertexAttributeDescriptions = &marker_attribute};

        VkGraphicsPipelineCreateInfo marker_pipeline_info = pipeline_create_info;
        marker_pipeline_info.pStages = marker_stages;
        marker_pipeline_info.pVertexInputState = &marker_vertex_input;
        marker_pipeline_info.layout = vk_marker_pipeline_layout;

        if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &marker_pipeline_info,
                                      nullptr, &vk_marker_pipeline) != VK_SUCCESS) {
            std::cerr << "Failed to create marker graphics pipeline\n";
        }

        // Каркас конуса прожектора — те же шейдеры, но топология LINE_LIST.
        VkPipelineInputAssemblyStateCreateInfo cone_assembly = assembly_state_info;
        cone_assembly.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;

        VkGraphicsPipelineCreateInfo cone_pipeline_info = marker_pipeline_info;
        cone_pipeline_info.pInputAssemblyState = &cone_assembly;

        if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &cone_pipeline_info,
                                      nullptr, &vk_spot_cone_pipeline) != VK_SUCCESS) {
            std::cerr << "Failed to create spotlight cone pipeline\n";
        }

        vkDestroyShaderModule(device, marker_vert, nullptr);
        vkDestroyShaderModule(device, marker_frag, nullptr);
    } else {
        std::cerr << "Failed to load marker shaders, light markers disabled\n";
    }

    return true;
}


void shutdown() {
    auto& ctx = graphics::internal::context;
    VkDevice device = ctx.device;

    if (device != VK_NULL_HANDLE) {
        vkQueueWaitIdle(ctx.graphics_queue);
    }

    if (vk_spot_cone_pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, vk_spot_cone_pipeline, nullptr);
        vk_spot_cone_pipeline = VK_NULL_HANDLE;
    }
    if (vk_marker_pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, vk_marker_pipeline, nullptr);
        vk_marker_pipeline = VK_NULL_HANDLE;
    }
    if (vk_marker_pipeline_layout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(device, vk_marker_pipeline_layout, nullptr);
        vk_marker_pipeline_layout = VK_NULL_HANDLE;
    }
    if (vk_pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, vk_pipeline, nullptr);
        vk_pipeline = VK_NULL_HANDLE;
    }
    if (vk_pipeline_layout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(device, vk_pipeline_layout, nullptr);
        vk_pipeline_layout = VK_NULL_HANDLE;
    }
    if (vk_shadow_pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, vk_shadow_pipeline, nullptr);
        vk_shadow_pipeline = VK_NULL_HANDLE;
    }
    if (vk_shadow_pipeline_layout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(device, vk_shadow_pipeline_layout, nullptr);
        vk_shadow_pipeline_layout = VK_NULL_HANDLE;
    }

    if (vk_descriptor_pool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(device, vk_descriptor_pool, nullptr);
        vk_descriptor_pool = VK_NULL_HANDLE;
    }
    if (vk_layout_scene != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(device, vk_layout_scene, nullptr);
        vk_layout_scene = VK_NULL_HANDLE;
    }
    if (vk_layout_material != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(device, vk_layout_material, nullptr);
        vk_layout_material = VK_NULL_HANDLE;
    }

    for (Texture& texture : textures) {
        if (texture.sampler != VK_NULL_HANDLE) {
            vkDestroySampler(device, texture.sampler, nullptr);
            texture.sampler = VK_NULL_HANDLE;
        }
        if (texture.view != VK_NULL_HANDLE) {
            vkDestroyImageView(device, texture.view, nullptr);
            texture.view = VK_NULL_HANDLE;
        }
        if (texture.image != VK_NULL_HANDLE) {
            vmaDestroyImage(ctx.allocator, texture.image, texture.allocation);
            texture.image = VK_NULL_HANDLE;
            texture.allocation = VK_NULL_HANDLE;
        }
    }
    textures.clear();

    if (vk_shadow_sampler != VK_NULL_HANDLE) {
        vkDestroySampler(device, vk_shadow_sampler, nullptr);
        vk_shadow_sampler = VK_NULL_HANDLE;
    }
    if (vk_shadow_view != VK_NULL_HANDLE) {
        vkDestroyImageView(device, vk_shadow_view, nullptr);
        vk_shadow_view = VK_NULL_HANDLE;
    }
    if (vk_shadow_image != VK_NULL_HANDLE) {
        vmaDestroyImage(ctx.allocator, vk_shadow_image, vk_shadow_allocation);
        vk_shadow_image = VK_NULL_HANDLE;
        vk_shadow_allocation = VK_NULL_HANDLE;
    }
    if (vk_spot_shadow_view != VK_NULL_HANDLE) {
        vkDestroyImageView(device, vk_spot_shadow_view, nullptr);
        vk_spot_shadow_view = VK_NULL_HANDLE;
    }
    if (vk_spot_shadow_image != VK_NULL_HANDLE) {
        vmaDestroyImage(ctx.allocator, vk_spot_shadow_image,
                        vk_spot_shadow_allocation);
        vk_spot_shadow_image = VK_NULL_HANDLE;
        vk_spot_shadow_allocation = VK_NULL_HANDLE;
    }

    auto destroy_mesh = [&ctx](Mesh& mesh) {
        if (mesh.index_buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(ctx.allocator, mesh.index_buffer, mesh.index_allocation);
            mesh.index_buffer = VK_NULL_HANDLE;
            mesh.index_allocation = VK_NULL_HANDLE;
        }
        if (mesh.vertex_buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(ctx.allocator, mesh.vertex_buffer, mesh.vertex_allocation);
            mesh.vertex_buffer = VK_NULL_HANDLE;
            mesh.vertex_allocation = VK_NULL_HANDLE;
        }
    };

    destroy_mesh(cube_mesh);
    destroy_mesh(spot_cone_mesh);
    destroy_mesh(floor_mesh);
    destroy_mesh(wall_mesh);

    if (vk_model_buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(ctx.allocator, vk_model_buffer, vk_model_buffer_allocation);
        vk_model_buffer = VK_NULL_HANDLE;
        vk_model_buffer_memory = nullptr;
    }
    if (vk_scene_buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(ctx.allocator, vk_scene_buffer, vk_scene_buffer_allocation);
        vk_scene_buffer = VK_NULL_HANDLE;
        vk_scene_buffer_memory = nullptr;
    }
    if (vk_point_light_buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(ctx.allocator, vk_point_light_buffer, vk_point_light_allocation);
        vk_point_light_buffer = VK_NULL_HANDLE;
        vk_point_light_memory = nullptr;
    }
    if (vk_spot_light_buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(ctx.allocator, vk_spot_light_buffer, vk_spot_light_allocation);
        vk_spot_light_buffer = VK_NULL_HANDLE;
        vk_spot_light_memory = nullptr;
    }

    if (vk_transfer_fence != VK_NULL_HANDLE) {
        vkDestroyFence(device, vk_transfer_fence, nullptr);
        vk_transfer_fence = VK_NULL_HANDLE;
    }
    if (vk_transfer_command_pool != VK_NULL_HANDLE) {
        vkDestroyCommandPool(device, vk_transfer_command_pool, nullptr);
        vk_transfer_command_pool = VK_NULL_HANDLE;
    }
}

// ============================================================================
// Обновление состояния и интерфейс
// ============================================================================

// ЛР4: матрица «солнца» — ортографическая камера, смотрящая вдоль
// направления света. Позиция камеры отодвинута от центра сцены назад,
// чтобы все объекты попали
glm::mat4 makeSunLightMatrix(const glm::vec3& light_direction, float extent) {
    glm::vec3 dir = light_direction;
    if (glm::length(dir) < 1e-4f) {
        dir = glm::vec3(0.0f, -1.0f, 0.0f);
    }
    dir = glm::normalize(dir);

    const glm::vec3 center(0.0f, 0.5f, 0.0f);
    const float distance = 12.0f;

    glm::vec3 up(0.0f, 1.0f, 0.0f);
    if (std::abs(glm::dot(dir, up)) > 0.98f) {
        up = glm::vec3(1.0f, 0.0f, 0.0f);
    }

    const glm::mat4 view = glm::lookAt(center - dir * distance, center, up);
    glm::mat4 proj = glm::ortho(-extent, extent, -extent, extent,
                                0.1f, distance * 2.5f);
    proj[1][1] *= -1.0f;

    return proj * view;
}

// ЛР4: матрица прожектора — перспективная камера из позиции источника
// вдоль его направления. Угол обзора чуть больше внешнего конуса.
glm::mat4 makeSpotLightMatrix(const SpotLight& spot) {
    const glm::vec3 position = glm::vec3(spot.position);

    glm::vec3 direction = glm::vec3(spot.direction);
    if (glm::length(direction) < 1e-4f) {
        direction = glm::vec3(0.0f, -1.0f, 0.0f);
    }
    direction = glm::normalize(direction);

    glm::vec3 up(0.0f, 1.0f, 0.0f);
    if (std::abs(glm::dot(direction, up)) > 0.98f) {
        up = glm::vec3(1.0f, 0.0f, 0.0f);
    }

    const float outer_cos = glm::clamp(spot.angles.y, -1.0f, 1.0f);
    float half_angle = glm::acos(outer_cos);
    half_angle = glm::clamp(half_angle, glm::radians(5.0f),
                            glm::radians(85.0f));

    const glm::mat4 view = glm::lookAt(position, position + direction, up);
    glm::mat4 proj = glm::perspective(half_angle * 2.0f, 1.0f, 0.5f, 10.0f);
    proj[1][1] *= -1.0f;

    return proj * view;
}

void update(double time) {

    const ImVec2 display_size = ImGui::GetIO().DisplaySize;
    ImGui::SetNextWindowPos(ImVec2(std::max(display_size.x - 450.0f, 10.0f), 20.0f),
                            ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(430.0f, std::max(display_size.y - 40.0f, 200.0f)),
                             ImGuiCond_FirstUseEver);

    if (ImGui::Begin("ЛР4: Тени (shadow mapping)")) {
        if (ImGui::CollapsingHeader("Камера", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::Checkbox("Перспективная проекция", &is_perspective_mode);
            ImGui::SliderFloat("Поворот (Yaw)", &camera_yaw, -360.0f, 360.0f);
            ImGui::SliderFloat("Наклон (Pitch)", &camera_pitch, -89.0f, 89.0f);
            ImGui::SliderFloat3("Позиция камеры", &camera_pos.x, -10.0f, 10.0f);
            ImGui::SliderFloat("Угол обзора (FOV)", &camera_fov, 10.0f, 90.0f);
        }

        if (ImGui::CollapsingHeader("Материалы кубов (выбор текстуры)",
                                    ImGuiTreeNodeFlags_DefaultOpen)) {
            static const char* const object_labels[] = {
                "Главный куб", "Малый куб"};

            const int cube_count =
                std::min<int>(2, static_cast<int>(scene_objects.size()));

            for (int i = 0; i < cube_count; ++i) {
                SceneObject& object = scene_objects[i];
                ImGui::PushID(i);

                ImGui::Text("%s", object_labels[i]);
                ImGui::SetNextItemWidth(-1.0f);
                ImGui::Combo("##material", &object.material, MATERIAL_NAMES, MATERIAL_COUNT);

                ImGui::PopID();
            }
        }

        if (ImGui::CollapsingHeader("Трансформации кубов",
                                    ImGuiTreeNodeFlags_DefaultOpen)) {
            static const char* const transform_labels[] = {
                "Главный куб", "Малый куб"};

            const int cube_count =
                std::min<int>(2, static_cast<int>(scene_objects.size()));

            for (int i = 0; i < cube_count; ++i) {
                SceneObject& object = scene_objects[i];
                ImGui::PushID(3000 + i);

                ImGui::Text("%s", transform_labels[i]);
                ImGui::SliderFloat2("Смещение X/Y", &object.position.x, -4.0f, 4.0f);
                ImGui::SliderFloat("Смещение Z", &object.position.z, -4.0f, 4.0f);
                ImGui::SliderFloat3("Поворот XYZ, °", &object.rotation_deg.x,
                                    -180.0f, 180.0f);
                ImGui::SliderFloat3("Масштаб", &object.scale.x, 0.1f, 3.0f);
                ImGui::Separator();

                ImGui::PopID();
            }
        }

        if (ImGui::CollapsingHeader("Нетривиальное сэмплирование (главный куб)",
                                    ImGuiTreeNodeFlags_DefaultOpen)) {
            SceneObject& main_object = scene_objects[0];

            ImGui::Checkbox("Включить эффект",
                            &main_object.fancy_sampling);

            static const char* const sampling_modes[] = {
                "Emboss / рельеф",
                "Chromatic aberration / сдвиг каналов",
                "Vortex / галактика"};

            ImGui::Combo("Режим", &main_object.sampling_mode, sampling_modes,
                         static_cast<int>(sizeof(sampling_modes) / sizeof(sampling_modes[0])));
            ImGui::SliderFloat("Сила эффекта", &main_object.sampling_strength, 0.0f, 3.0f);
            ImGui::ColorEdit3("Цвет модуляции", &main_object.sampling_tint.x);
            ImGui::SliderFloat("Скорость эффекта", &sampling_speed, 0.0f, 3.0f);
        }

        if (ImGui::CollapsingHeader("Материал главного куба",
                                    ImGuiTreeNodeFlags_DefaultOpen)) {
            Material& material = materials[scene_objects[0].material];

            ImGui::Text("Активный материал: %s", material.name);
            ImGui::ColorEdit3("Оттенок (tint)", &material.tint.x);
            ImGui::ColorEdit3("Цвет блика", &material.specular_color.x);
            ImGui::SliderFloat("Блеск (shininess)", &material.shininess, 1.0f, 256.0f);
            ImGui::SliderFloat("Сила блика (specular)", &material.specular_strength,
                               0.0f, 4.0f);
            ImGui::TextDisabled("Блик считается по specular-карте активного материала.");

            const bool has_emissive = material.emissive_texture >= 0;
            ImGui::BeginDisabled(!has_emissive);
            ImGui::SliderFloat("Сила свечения (emissive)", &material.emissive_strength,
                               0.0f, 6.0f);
            ImGui::EndDisabled();
            if (has_emissive) {
                ImGui::TextDisabled("Свечение видно у материала «Звёзды».");
            } else {
                ImGui::TextDisabled("У этого материала нет emissive-карты (только «Звёзды»).");
            }

            ImGui::Checkbox("Отладка: показать только блик", &show_specular_only);
        }

        if (ImGui::CollapsingHeader("Освещение", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::Checkbox("Ночной режим (только emissive)", &night_mode);
            ImGui::SliderFloat3("Направление солнца", dir_light_direction, -1.0f, 1.0f);
            ImGui::ColorEdit3("Цвет солнца", dir_light_color);
            ImGui::SliderFloat("Яркость солнца", &dir_light_intensity, 0.0f, 3.0f);
            ImGui::ColorEdit3("Фоновый свет (Ambient)", ambient_color);
            ImGui::Checkbox("Показывать маркеры источников света", &show_light_markers);
        }

        if (ImGui::CollapsingHeader("Тени (ЛР4)", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::Checkbox("Тени солнца", &shadows_enabled);
            ImGui::Checkbox("Тени прожектора №0", &spot_shadows_enabled);
            ImGui::Checkbox("Отладка: показать карту теней", &show_shadow_debug);
            ImGui::SliderFloat("Ортографическая область", &shadow_ortho_size,
                               1.0f, 20.0f);
            ImGui::SliderFloat("Constant bias", &shadow_bias_constant,
                               0.0f, 0.01f, "%.5f");
            ImGui::SliderFloat("Slope bias", &shadow_bias_slope,
                               0.0f, 5.0f);
            ImGui::SliderFloat("Сила тени", &shadow_strength, 0.0f, 1.0f);
            ImGui::SliderFloat("Сила тени прожектора", &spot_shadow_strength,
                               0.0f, 1.0f);
        }

        if (ImGui::CollapsingHeader("Точечные источники (лампочки)")) {
            ImGui::Text("Лампочки: %d / %d", static_cast<int>(point_lights.size()),
                        static_cast<int>(MAX_LIGHTS));

            if (point_lights.size() < MAX_LIGHTS &&
                ImGui::Button("Добавить лампочку (+)", ImVec2(-1.0f, 0.0f))) {
                PointLight new_light{};
                new_light.position = glm::vec4(0.0f, 1.0f, 1.0f, 1.0f);
                new_light.color = glm::vec4(1.0f, 1.0f, 1.0f, 1.0f);
                new_light.atten = glm::vec4(1.0f, 0.09f, 0.032f, 0.0f);
                point_lights.push_back(new_light);
            }

            for (size_t i = 0; i < point_lights.size(); ++i) {
                ImGui::PushID(static_cast<int>(i + 1000));

                char label[64];
                std::snprintf(label, sizeof(label), "Лампочка #%d", static_cast<int>(i));

                if (ImGui::CollapsingHeader(label)) {
                    ImGui::SliderFloat3("Позиция в мире", &point_lights[i].position.x,
                                        -5.0f, 5.0f);

                    float color[3] = {point_lights[i].color.x, point_lights[i].color.y,
                                      point_lights[i].color.z};
                    if (ImGui::ColorEdit3("Цвет света", color)) {
                        point_lights[i].color.x = color[0];
                        point_lights[i].color.y = color[1];
                        point_lights[i].color.z = color[2];
                    }

                    ImGui::SliderFloat("Интенсивность", &point_lights[i].color.w,
                                       0.0f, 10.0f);
                    ImGui::SliderFloat3("Затухание (const, linear, quad)",
                                        &point_lights[i].atten.x, 0.0f, 2.0f);

                    if (ImGui::Button("Удалить источник", ImVec2(-1.0f, 0.0f))) {
                        point_lights.erase(point_lights.begin() + i);
                        ImGui::PopID();
                        break;
                    }
                }

                ImGui::PopID();
            }
        }

        if (ImGui::CollapsingHeader("Прожекторы")) {
            ImGui::Text("Прожекторы: %d / %d", static_cast<int>(spot_lights.size()),
                        static_cast<int>(MAX_LIGHTS));

            if (spot_lights.size() < MAX_LIGHTS &&
                ImGui::Button("Добавить прожектор (+)", ImVec2(-1.0f, 0.0f))) {
                SpotLight new_spot{};
                new_spot.position = glm::vec4(0.0f, 2.0f, 0.0f, 1.0f);
                new_spot.direction = glm::vec4(0.0f, -1.0f, 0.0f, 0.0f);
                new_spot.color = glm::vec4(1.0f, 1.0f, 0.8f, 1.0f);
                new_spot.atten = glm::vec4(1.0f, 0.09f, 0.032f, 0.0f);
                new_spot.angles = glm::vec4(glm::cos(glm::radians(15.0f)),
                                            glm::cos(glm::radians(25.0f)), 0.0f, 0.0f);
                spot_lights.push_back(new_spot);
            }

            for (size_t i = 0; i < spot_lights.size(); ++i) {
                ImGui::PushID(static_cast<int>(i + 2000));

                char label[64];
                std::snprintf(label, sizeof(label), "Прожектор #%d", static_cast<int>(i));

                if (ImGui::CollapsingHeader(label)) {
                    ImGui::SliderFloat3("Позиция в мире", &spot_lights[i].position.x,
                                        -5.0f, 5.0f);
                    ImGui::SliderFloat3("Направление луча", &spot_lights[i].direction.x,
                                        -1.0f, 1.0f);

                    float color[3] = {spot_lights[i].color.x, spot_lights[i].color.y,
                                      spot_lights[i].color.z};
                    if (ImGui::ColorEdit3("Цвет луча", color)) {
                        spot_lights[i].color.x = color[0];
                        spot_lights[i].color.y = color[1];
                        spot_lights[i].color.z = color[2];
                    }

                    ImGui::SliderFloat("Интенсивность", &spot_lights[i].color.w,
                                       0.0f, 10.0f);
                    ImGui::SliderFloat3("Затухание (const, linear, quad)",
                                        &spot_lights[i].atten.x, 0.0f, 2.0f);

                    float inner_deg = glm::degrees(glm::acos(spot_lights[i].angles.x));
                    float outer_deg = glm::degrees(glm::acos(spot_lights[i].angles.y));

                    if (ImGui::SliderFloat("Внутренний угол (град)", &inner_deg,
                                           1.0f, 89.0f)) {
                        spot_lights[i].angles.x = glm::cos(glm::radians(inner_deg));
                    }
                    if (ImGui::SliderFloat("Внешний угол (град)", &outer_deg,
                                           inner_deg, 90.0f)) {
                        spot_lights[i].angles.y = glm::cos(glm::radians(outer_deg));
                    }

                    if (ImGui::Button("Удалить прожектор", ImVec2(-1.0f, 0.0f))) {
                        spot_lights.erase(spot_lights.begin() + i);
                        ImGui::PopID();
                        break;
                    }
                }

                ImGui::PopID();
            }
        }
    }
    ImGui::End();

    // Камера
    glm::vec3 front;
    front.x = glm::cos(glm::radians(camera_yaw)) * glm::cos(glm::radians(camera_pitch));
    front.y = glm::sin(glm::radians(camera_pitch));
    front.z = glm::sin(glm::radians(camera_yaw)) * glm::cos(glm::radians(camera_pitch));
    camera_front = glm::normalize(front);

    const glm::mat4 view = glm::lookAt(camera_pos, camera_pos + camera_front, camera_up);

    auto& ctx = graphics::internal::context;
    const float width = static_cast<float>(ctx.swapchain_extent.width);
    const float height = static_cast<float>(ctx.swapchain_extent.height);
    const float aspect = (height > 0.0f) ? (width / height) : 1.0f;

    glm::mat4 proj = glm::mat4(1.0f);
    if (is_perspective_mode) {
        proj = glm::perspective(glm::radians(camera_fov), aspect, 0.1f, 100.0f);
    } else {
        const float ortho_size = 2.0f;
        proj = glm::ortho(-ortho_size * aspect, ortho_size * aspect,
                          -ortho_size, ortho_size, 0.1f, 100.0f);
    }
    proj[1][1] *= -1.0f;

    // Данные сцены 
    pending_scene.view_projection = proj * view;
    pending_scene.camera_position = glm::vec4(camera_pos, 1.0f);

    const glm::vec3 ambient = night_mode ? glm::vec3(0.01f, 0.01f, 0.02f)
                                         : glm::make_vec3(ambient_color);
    pending_scene.ambient = glm::vec4(ambient, 1.0f);

    glm::vec3 sun_dir = glm::make_vec3(dir_light_direction);
    if (glm::length(sun_dir) > 0.001f) {
        sun_dir = glm::normalize(sun_dir);
    }
    pending_scene.light_direction = glm::vec4(sun_dir, 0.0f);

    const float sun_intensity = night_mode ? 0.02f : dir_light_intensity;
    pending_scene.light_color_intensity =
        glm::vec4(glm::make_vec3(dir_light_color), sun_intensity);

    pending_scene.light_counts = glm::uvec4(
        static_cast<uint32_t>(point_lights.size()),
        static_cast<uint32_t>(spot_lights.size()), 0, 0);

    // ЛР4: матрицы теней и их параметры.
    pending_scene.light_view_projection =
        makeSunLightMatrix(sun_dir, shadow_ortho_size);

    if (!spot_lights.empty()) {
        pending_scene.spot_light_view_projection =
            makeSpotLightMatrix(spot_lights[0]);
    } else {
        pending_scene.spot_light_view_projection = glm::mat4(1.0f);
    }

    pending_scene.shadow_params = glm::vec4(
        shadow_bias_constant,
        shadow_bias_slope,
        shadows_enabled ? 1.0f : 0.0f,
        (spot_shadows_enabled && !spot_lights.empty()) ? 1.0f : 0.0f);

    pending_scene.shadow_extra =
        glm::vec4(glm::clamp(shadow_strength, 0.0f, 1.0f),
                  glm::clamp(spot_shadow_strength, 0.0f, 1.0f),
                  0.0f, 0.0f);

    // Матрицы всех объектов 
    pending_models.clear();
    pending_models.reserve(scene_objects.size());

    for (const SceneObject& object : scene_objects) {
        glm::mat4 model = glm::translate(glm::mat4(1.0f), object.position);
        model = glm::rotate(model, glm::radians(object.rotation_deg.x),
                            glm::vec3(1.0f, 0.0f, 0.0f));
        model = glm::rotate(model, glm::radians(object.rotation_deg.y),
                            glm::vec3(0.0f, 1.0f, 0.0f));
        model = glm::rotate(model, glm::radians(object.rotation_deg.z),
                            glm::vec3(0.0f, 0.0f, 1.0f));
        model = glm::scale(model, object.scale);

        const glm::mat3 linear = glm::mat3(model);
        const glm::mat3 normal_matrix = glm::transpose(glm::inverse(linear));

        ModelUniforms uniforms{};
        uniforms.model = model;
        uniforms.normal_matrix = glm::mat4(normal_matrix);

        const Material& material = materials[object.material];
        uniforms.tint = glm::vec4(material.tint, 1.0f);
        uniforms.specular = glm::vec4(material.specular_color, material.shininess);
        uniforms.params = glm::vec4(material.specular_strength,
                                    material.emissive_strength, 0.0f, 0.0f);

        pending_models.push_back(uniforms);

        if (pending_models.size() >= MAX_MODELS) {
            break;
        }
    }

    if (last_update_time >= 0.0) {
        const double delta = std::clamp(time - last_update_time, 0.0, 0.1);
        effect_phase += static_cast<float>(delta) * sampling_speed;
    }
    last_update_time = time;
}

glm::mat4 orientationFromDirection(const glm::vec3& direction) {
    const glm::vec3 from(0.0f, 1.0f, 0.0f);
    if (glm::length(direction) < 1e-5f) {
        return glm::mat4(1.0f);
    }

    const glm::vec3 to = glm::normalize(direction);
    const float cos_angle = glm::clamp(glm::dot(from, to), -1.0f, 1.0f);

    if (cos_angle > 0.9999f) {
        return glm::mat4(1.0f);
    }
    if (cos_angle < -0.9999f) {
        return glm::rotate(glm::mat4(1.0f), 3.14159265f, glm::vec3(1.0f, 0.0f, 0.0f));
    }

    const glm::vec3 axis = glm::normalize(glm::cross(from, to));
    return glm::rotate(glm::mat4(1.0f), glm::acos(cos_angle), axis);
}

const Mesh& meshForObject(const SceneObject& object) {
    switch (object.mesh) {
        case MESH_FLOOR: return floor_mesh;
        case MESH_WALL: return wall_mesh;
        default: return cube_mesh;
    }
}

void render(const graphics::internal::FrameData& fd) {
    if (fd.command_buffer == VK_NULL_HANDLE || vk_pipeline == VK_NULL_HANDLE) {
        return;
    }

    auto& ctx = graphics::internal::context;
    
    if (vk_scene_buffer_memory != nullptr) {
        std::memcpy(vk_scene_buffer_memory, &pending_scene, sizeof(SceneUniforms));
        vmaFlushAllocation(ctx.allocator, vk_scene_buffer_allocation, 0, VK_WHOLE_SIZE);
    }

    if (vk_model_buffer_memory != nullptr) {
        std::byte* base = static_cast<std::byte*>(vk_model_buffer_memory);
        for (size_t i = 0; i < pending_models.size(); ++i) {
            std::memcpy(base + static_cast<VkDeviceSize>(i) * vk_model_stride,
                        &pending_models[i], sizeof(ModelUniforms));
        }
        vmaFlushAllocation(ctx.allocator, vk_model_buffer_allocation, 0, VK_WHOLE_SIZE);
    }

    // Ночной режим: гасим точечные источники и прожекторы, чтобы в сцене
    // остался только emissive
    const float light_scale = night_mode ? 0.0f : 1.0f;

    if (vk_point_light_memory != nullptr && !point_lights.empty()) {
        const size_t count = std::min<size_t>(point_lights.size(), MAX_LIGHTS);
        for (size_t i = 0; i < count; ++i) {
            PointLight light = point_lights[i];
            light.color.w *= light_scale;
            std::memcpy(static_cast<std::byte*>(vk_point_light_memory) +
                            i * sizeof(PointLight),
                        &light, sizeof(PointLight));
        }
        vmaFlushAllocation(ctx.allocator, vk_point_light_allocation, 0, VK_WHOLE_SIZE);
    }

    if (vk_spot_light_memory != nullptr && !spot_lights.empty()) {
        const size_t count = std::min<size_t>(spot_lights.size(), MAX_LIGHTS);
        for (size_t i = 0; i < count; ++i) {
            SpotLight light = spot_lights[i];
            light.color.w *= light_scale;
            std::memcpy(static_cast<std::byte*>(vk_spot_light_memory) +
                            i * sizeof(SpotLight),
                        &light, sizeof(SpotLight));
        }
        vmaFlushAllocation(ctx.allocator, vk_spot_light_allocation, 0, VK_WHOLE_SIZE);
    }

    vkResetCommandBuffer(fd.command_buffer, 0);

    VkCommandBufferBeginInfo command_buffer_begin{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};

    vkBeginCommandBuffer(fd.command_buffer, &command_buffer_begin);

    // ЛР4: проходы карт теней. Каждый проход - dynamic rendering без
    // VkRenderPass/VkFramebuffer: есть только depth-вложение.
    auto draw_shadow_pass = [&](VkImage image, VkImageView view,
                                const glm::mat4& light_view_projection) {
        // Карта теней читается главным шейдером, поэтому между кадрами
        // лежит в SHADER_READ_ONLY_OPTIMAL.
        transitionImageLayout(fd.command_buffer, image,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                              VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                              VK_ACCESS_SHADER_READ_BIT,
                              VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                              VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                              VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                  VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT);

        VkRenderingAttachmentInfo depth_attachment{
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = view,
            .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue = {.depthStencil = {1.0f, 0}}};

        VkRenderingInfo rendering_info{
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {.offset = {0, 0},
                           .extent = {SHADOW_MAP_SIZE, SHADOW_MAP_SIZE}},
            .layerCount = 1,
            .colorAttachmentCount = 0,
            .pColorAttachments = nullptr,
            .pDepthAttachment = &depth_attachment,
            .pStencilAttachment = nullptr};

        vkCmdBeginRendering(fd.command_buffer, &rendering_info);

        VkViewport shadow_viewport{
            .x = 0.0f,
            .y = 0.0f,
            .width = static_cast<float>(SHADOW_MAP_SIZE),
            .height = static_cast<float>(SHADOW_MAP_SIZE),
            .minDepth = 0.0f,
            .maxDepth = 1.0f};
        VkRect2D shadow_scissor{
            .offset = {0, 0},
            .extent = {SHADOW_MAP_SIZE, SHADOW_MAP_SIZE}};

        vkCmdSetViewport(fd.command_buffer, 0, 1, &shadow_viewport);
        vkCmdSetScissor(fd.command_buffer, 0, 1, &shadow_scissor);

        vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          vk_shadow_pipeline);

        VkBuffer shadow_vertex_buffer = VK_NULL_HANDLE;
        VkBuffer shadow_index_buffer = VK_NULL_HANDLE;

        const size_t object_count =
            std::min(scene_objects.size(), pending_models.size());
        for (size_t i = 0; i < object_count; ++i) {
            const SceneObject& object = scene_objects[i];
            const Mesh& mesh = meshForObject(object);
            if (mesh.index_count == 0) {
                continue;
            }

            if (shadow_vertex_buffer != mesh.vertex_buffer) {
                VkDeviceSize vertex_offset = 0;
                vkCmdBindVertexBuffers(fd.command_buffer, 0, 1,
                                       &mesh.vertex_buffer, &vertex_offset);
                shadow_vertex_buffer = mesh.vertex_buffer;
            }
            if (shadow_index_buffer != mesh.index_buffer) {
                vkCmdBindIndexBuffer(fd.command_buffer, mesh.index_buffer, 0,
                                     VK_INDEX_TYPE_UINT32);
                shadow_index_buffer = mesh.index_buffer;
            }

            ShadowPushConstants push_data{};
            push_data.light_view_projection = light_view_projection;
            push_data.model = pending_models[i].model;

            vkCmdPushConstants(fd.command_buffer, vk_shadow_pipeline_layout,
                               VK_SHADER_STAGE_VERTEX_BIT, 0,
                               sizeof(ShadowPushConstants), &push_data);

            vkCmdDrawIndexed(fd.command_buffer, mesh.index_count, 1, 0, 0, 0);
        }

        vkCmdEndRendering(fd.command_buffer);

        // Возвращаем карту в состояние, в котором её ждёт sampler2DShadow.
        transitionImageLayout(fd.command_buffer, image,
                              VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                              VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                              VK_ACCESS_SHADER_READ_BIT,
                              VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                  VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                              VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    };

    if (shadows_enabled && vk_shadow_pipeline != VK_NULL_HANDLE) {
        draw_shadow_pass(vk_shadow_image, vk_shadow_view,
                         pending_scene.light_view_projection);
    }
    if (spot_shadows_enabled && !spot_lights.empty() &&
        vk_shadow_pipeline != VK_NULL_HANDLE) {
        draw_shadow_pass(vk_spot_shadow_image, vk_spot_shadow_view,
                         pending_scene.spot_light_view_projection);
    }

    const float background = night_mode ? 0.01f : 0.09f;

    VkClearValue clear_values[2];
    clear_values[0].color = {.float32 = {background, background, background * 1.3f, 1.0f}};
    clear_values[1].depthStencil = {.depth = 1.0f, .stencil = 0};

    VkRenderPassBeginInfo render_pass_begin{
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = ctx.render_pass,
        .framebuffer = fd.framebuffer,
        .renderArea = {.offset = {0, 0}, .extent = ctx.swapchain_extent},
        .clearValueCount = 2,
        .pClearValues = clear_values};

    vkCmdBeginRenderPass(fd.command_buffer, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);

    VkViewport viewport{
        .x = 0.0f,
        .y = 0.0f,
        .width = static_cast<float>(ctx.swapchain_extent.width),
        .height = static_cast<float>(ctx.swapchain_extent.height),
        .minDepth = 0.0f,
        .maxDepth = 1.0f};

    VkRect2D scissor{
        .offset = {0, 0},
        .extent = ctx.swapchain_extent};

    vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
    vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

    vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, vk_pipeline);

    // Set 0 (сцена) общий для всех объектов.
    vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout, 0, 1, &vk_set_scene, 0, nullptr);

    VkBuffer bound_vertex_buffer = VK_NULL_HANDLE;
    VkBuffer bound_index_buffer = VK_NULL_HANDLE;

    const size_t object_count = std::min(scene_objects.size(), pending_models.size());
    for (size_t i = 0; i < object_count; ++i) {
        const SceneObject& object = scene_objects[i];
        const Mesh& mesh = meshForObject(object);
        if (mesh.index_count == 0) {
            continue;
        }
        const Material& material = materials[object.material];

        if (bound_vertex_buffer != mesh.vertex_buffer) {
            VkDeviceSize vertex_offset = 0;
            vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &mesh.vertex_buffer,
                                   &vertex_offset);
            bound_vertex_buffer = mesh.vertex_buffer;
        }

        if (bound_index_buffer != mesh.index_buffer) {
            vkCmdBindIndexBuffer(fd.command_buffer, mesh.index_buffer, 0,
                                 VK_INDEX_TYPE_UINT32);
            bound_index_buffer = mesh.index_buffer;
        }

        // Set 1 привязывается с динамическим сдвигом для конкретного объекта.
        const uint32_t dynamic_offset =
            static_cast<uint32_t>(static_cast<VkDeviceSize>(i) * vk_model_stride);

        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                vk_pipeline_layout, 1, 1, &material.descriptor_set,
                                1, &dynamic_offset);

        SamplingPushConstants push_constants{};
        push_constants.time = effect_phase;
        push_constants.flags = (object.fancy_sampling ? 1u : 0u) |
                               (show_specular_only ? 2u : 0u) |
                               (show_shadow_debug ? 4u : 0u);
        push_constants.mode = static_cast<uint32_t>(object.sampling_mode);
        push_constants.strength = object.sampling_strength;
        push_constants.tint = glm::vec4(object.sampling_tint, 1.0f);

        vkCmdPushConstants(fd.command_buffer, vk_pipeline_layout,
                           VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                           sizeof(SamplingPushConstants), &push_constants);

        vkCmdDrawIndexed(fd.command_buffer, mesh.index_count, 1, 0, 0, 0);
    }

    // Маркеры источников света 
    if (show_light_markers && vk_marker_pipeline != VK_NULL_HANDLE &&
        cube_mesh.index_count > 0) {
        vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          vk_marker_pipeline);

        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                vk_marker_pipeline_layout, 0, 1, &vk_set_scene,
                                0, nullptr);

        VkDeviceSize vertex_offset = 0;
        vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &cube_mesh.vertex_buffer,
                               &vertex_offset);
        vkCmdBindIndexBuffer(fd.command_buffer, cube_mesh.index_buffer, 0,
                             VK_INDEX_TYPE_UINT32);

        for (const PointLight& light : point_lights) {
            glm::mat4 marker_model = glm::mat4(1.0f);
            marker_model = glm::translate(marker_model, glm::vec3(light.position));
            marker_model = glm::scale(marker_model, glm::vec3(0.08f));

            MarkerPushConstants push_data{};
            push_data.model = marker_model;
            push_data.color = glm::vec4(glm::vec3(light.color), 1.0f);

            vkCmdPushConstants(fd.command_buffer, vk_marker_pipeline_layout,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                               0, sizeof(MarkerPushConstants), &push_data);

            vkCmdDrawIndexed(fd.command_buffer, cube_mesh.index_count, 1, 0, 0, 0);
        }

        for (const SpotLight& spot : spot_lights) {
            glm::mat4 marker_model = glm::mat4(1.0f);
            marker_model = glm::translate(marker_model, glm::vec3(spot.position));
            marker_model = glm::scale(marker_model, glm::vec3(0.08f));

            MarkerPushConstants push_data{};
            push_data.model = marker_model;
            push_data.color = glm::vec4(glm::vec3(spot.color), 1.0f);

            vkCmdPushConstants(fd.command_buffer, vk_marker_pipeline_layout,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                               0, sizeof(MarkerPushConstants), &push_data);

            vkCmdDrawIndexed(fd.command_buffer, cube_mesh.index_count, 1, 0, 0, 0);
        }

        // Направление и угол прожекторов — белый каркасный конус.
        if (vk_spot_cone_pipeline != VK_NULL_HANDLE && spot_cone_mesh.index_count > 0 &&
            !spot_lights.empty()) {
            vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              vk_spot_cone_pipeline);

            vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    vk_marker_pipeline_layout, 0, 1, &vk_set_scene,
                                    0, nullptr);

            VkDeviceSize cone_vertex_offset = 0;
            vkCmdBindVertexBuffers(fd.command_buffer, 0, 1,
                                   &spot_cone_mesh.vertex_buffer, &cone_vertex_offset);
            vkCmdBindIndexBuffer(fd.command_buffer, spot_cone_mesh.index_buffer, 0,
                                 VK_INDEX_TYPE_UINT32);

            for (const SpotLight& spot : spot_lights) {
                const float outer_cos = glm::clamp(spot.angles.y, -1.0f, 1.0f);
                const float outer_angle = glm::acos(outer_cos);
                const float cone_length = 1.3f;
                const float cone_radius =
                    std::max(std::tan(outer_angle) * cone_length, 0.02f);

                glm::mat4 cone_model =
                    glm::translate(glm::mat4(1.0f), glm::vec3(spot.position));
                cone_model = cone_model * orientationFromDirection(glm::vec3(spot.direction));
                cone_model = glm::scale(cone_model,
                                        glm::vec3(cone_radius, cone_length, cone_radius));

                MarkerPushConstants push_data{};
                push_data.model = cone_model;
                push_data.color = glm::vec4(1.0f, 1.0f, 1.0f, 1.0f);

                vkCmdPushConstants(fd.command_buffer, vk_marker_pipeline_layout,
                                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                   0, sizeof(MarkerPushConstants), &push_data);

                vkCmdDrawIndexed(fd.command_buffer, spot_cone_mesh.index_count, 1, 0, 0, 0);
            }
        }
    }

    vkCmdEndRenderPass(fd.command_buffer);
    vkEndCommandBuffer(fd.command_buffer);
}

} // namespace application
