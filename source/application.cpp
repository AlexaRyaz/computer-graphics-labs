#define GLM_FORCE_DEPTH_ZERO_TO_ONE 
#include "application.hpp"
#include <imgui.h>
#include <vector>
#include <iostream>
#include <fstream>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

namespace application {

    // Структура вершины
    struct Vertex {
        float position[3]; // X, Y, Z
        float color[3];    // R, G, B
        float normal[3];  // NX, NY, NZ - нормали
    };
    // Набор №0: Общие данные сцены (set = 0)
    struct SceneUniforms {
        alignas(16) glm::mat4 view_projection;         // Матрица камеры 
        alignas(16) glm::vec4 camera_position;         // XYZ — позиция; W не используется
        alignas(16) glm::vec4 ambient;                 // RGB — цвет фона; W не используется
        alignas(16) glm::vec4 light_direction;         // XYZ — направление солнца; W не используется
        alignas(16) glm::vec4 light_color_intensity;   // RGB — цвет солнца; W — интенсивность
        alignas(16) glm::uvec4 light_counts;           // X — число точечных ИС; Y — прожекторов; ZW не используются
    };

    // Набор №1: Данные конкретной модели (set = 1)
    struct ModelUniforms {
        alignas(16) glm::mat4 model;
        alignas(16) glm::vec4 color;                   // RGB — альбедо; W — прозрачность (1.0)
        alignas(16) glm::vec4 specular_shininess;      // RGB — цвет блика; W — коэффициент блеска alpha
    };
    // Структура точечного источника света 
    struct PointLight {
        alignas(16) glm::vec4 position;  // XYZ — позиция в мире; W — не используется
        alignas(16) glm::vec4 color;     // RGB — цвет лампочки; W — интенсивность
        alignas(16) glm::vec4 atten;     // X — constant, Y — linear, Z — quadratic; W — не используется
    };

    // Структура прожекторного источника света 
    struct SpotLight {
        alignas(16) glm::vec4 position;  // XYZ — позиция в мире; W — не используется
        alignas(16) glm::vec4 direction; // XYZ — направление луча; W — не используется
        alignas(16) glm::vec4 color;     // RGB — цвет; W — интенсивность
        alignas(16) glm::vec4 atten;     // X — constant, Y — linear, Z — quadratic; W — не используется
        alignas(16) glm::vec4 angles;    // X — cos(внутреннего угла), Y — cos(внешнего угла); ZW — не используются
    };

    // Константы для рендеринга маркеров ламп 
    struct MarkerPushConstants {
        alignas(16) glm::mat4 model;
        alignas(16) glm::vec4 color;
    };

    // Буферы нужны для отправки массивов с CPU на GPU
    // Ссылки на области памяти на видеокарте, где хранятся геометрия и порядок сборки треугольников
    // allocation находит свободное место, бронирует его и следит за его размером
    VkBuffer vk_vertex_buffer = VK_NULL_HANDLE;
    VmaAllocation vk_vertex_buffer_allocation = VK_NULL_HANDLE;
    VkBuffer vk_index_buffer = VK_NULL_HANDLE;
    VmaAllocation vk_index_buffer_allocation = VK_NULL_HANDLE;
    // Количество индексов для отрисовки
    uint32_t index_count = 0;

    // Макет конвейера (описывает, какие внешние ресурсы шейдеры конвейера ожидают получить во время рендеринга)
    VkPipelineLayout vk_pipeline_layout = VK_NULL_HANDLE;
    // Графический конвейер (в нем скомпилированные шейдеры, настройки глубины, правила смешивания цветов,формат вершин)
    VkPipeline vk_pipeline = VK_NULL_HANDLE; 
    // Переменные для визуализации маркеров ламп
    VkPipelineLayout vk_marker_pipeline_layout = VK_NULL_HANDLE;
    VkPipeline vk_marker_pipeline = VK_NULL_HANDLE; 
    bool show_light_markers = true; // Галочка отображения маркеров в ImGui


    // Буфер на видеокарте, куда каждый кадр записывается структура Uniforms
    // Буферы для сцены и модели
    VkBuffer vk_scene_buffer = VK_NULL_HANDLE;
    VmaAllocation vk_scene_buffer_allocation = VK_NULL_HANDLE;
    void* vk_scene_buffer_memory = nullptr;

    VkBuffer vk_model_buffer = VK_NULL_HANDLE;
    VmaAllocation vk_model_buffer_allocation = VK_NULL_HANDLE;
    void* vk_model_buffer_memory = nullptr; // Указатель

    // Списки источников света на CPU
    std::vector<PointLight> point_lights;
    std::vector<SpotLight> spot_lights;

    const uint32_t MAX_LIGHTS = 32; // Максимальный запас мест в буферах

    // Ресурсы для Storage Buffer точечного света
    VkBuffer vk_point_light_buffer = VK_NULL_HANDLE;
    VmaAllocation vk_point_light_allocation = VK_NULL_HANDLE;
    void* vk_point_light_memory = nullptr;

    // Ресурсы для Storage Buffer прожекторов
    VkBuffer vk_spot_light_buffer = VK_NULL_HANDLE;
    VmaAllocation vk_spot_light_allocation = VK_NULL_HANDLE;
    void* vk_spot_light_memory = nullptr;


    // Макет дескрипторов
    VkDescriptorSetLayout vk_layout_scene = VK_NULL_HANDLE; // Для Сцены (set=0)
    VkDescriptorSetLayout vk_layout_model = VK_NULL_HANDLE; // Для Модели (set=1)
    // Пул дескрипторов для выделения памяти под них
    VkDescriptorPool vk_descriptor_pool = VK_NULL_HANDLE; 
    
    // Два готовых дескриптора, которые мы будем биндить при рендере
    VkDescriptorSet vk_set_scene = VK_NULL_HANDLE;
    VkDescriptorSet vk_set_model = VK_NULL_HANDLE;

    // переменные камеры
    glm::vec3 camera_pos   = glm::vec3(0.0f, 0.0f, 5.0f); // Отодвинулись назад по Z
    glm::vec3 camera_front = glm::vec3(0.0f, 0.0f, -1.0f); // Смотрим вглубь экрана
    glm::vec3 camera_up    = glm::vec3(0.0f, 1.0f, 0.0f);  // Верх — ось Y

    float camera_yaw   = -90.0f; // Поворот влево-вправо
    float camera_pitch = 0.0f;   // Наклон вверх-вниз
    float camera_fov   = 45.0f;  // Угол обзора

    // Настройки материала куба 
    float mat_albedo[3]   = {1.0f, 0.2f, 0.2f}; // Базовый красный
    float mat_specular[3] = {1.0f, 1.0f, 1.0f}; // Белые блики
    float mat_shininess   = 32.0f;              // Коэффициент блеска alpha

    // Глобальный направленный свет (Солнце)
    float dir_light_direction[3] = {-1.0f, -1.0f, -0.5f};
    float dir_light_color[3]     = {1.0f, 1.0f, 0.9f}; // Слегка теплое солнце
    float ambient_color[3]       = {0.1f, 0.1f, 0.15f}; // Синеватая тень

    float rotation_angle = 0.0f; // Переменная угла поворота
    // Переменные для ползунков интерфейса 
    float pos_offset[2] = {0.0f, 0.0f}; // Позиция X, Y
    float rot_offset[2] = {0.0f, 0.0f}; // Поворот X, Y
    float scale_factor[3] = {1.0f, 1.0f, 1.0f}; // Масштаб X, Y, Z
    // Переменная для палитры цвета 
    float object_color[3] = {1.0f, 1.0f, 1.0f}; 

    bool is_perspective_mode = true; // Состояние переключателя в меню


    // Вспомогательная функция загрузки шейдеров
    VkShaderModule loadShaderModule(const char* path, VkDevice device) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file.is_open()) {
            std::cerr << "Failed to open shader file: " << path << "\n";
            return VK_NULL_HANDLE;
        }
        const size_t size = file.tellg();
        std::vector<uint32_t> buffer(size / sizeof(uint32_t));
        file.seekg(0);
        file.read(reinterpret_cast<char*>(buffer.data()), size);
        file.close();

        VkShaderModuleCreateInfo info{}; // Структура
        info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        info.codeSize = size;
        info.pCode = buffer.data();

        VkShaderModule result;

        if (vkCreateShaderModule(device, &info, nullptr, &result) != VK_SUCCESS) {
            return VK_NULL_HANDLE;
        }
        return result;
    }

    bool initialize() {
        // Дескриптор логического устройства, нужен для вызова функций Vulkan
        auto& graph_context = graphics::internal::context;
        VkDevice device = graph_context.device;

        // 24 вершины: по 4 на каждую из 6 граней для сохранения жестких ребер освещения
        const Vertex vertices[] = {
            // --- 1. Передняя грань (Нормаль направлена по оси +Z) ---
            {{-0.5f, -0.5f,  0.5f}, {1.0f, 1.0f, 1.0f}, {0.0f, 0.0f, 1.0f}}, // Лево-низ
            {{ 0.5f, -0.5f,  0.5f}, {1.0f, 1.0f, 1.0f}, {0.0f, 0.0f, 1.0f}}, // Право-низ
            {{ 0.5f,  0.5f,  0.5f}, {1.0f, 1.0f, 1.0f}, {0.0f, 0.0f, 1.0f}}, // Право-верх
            {{-0.5f,  0.5f,  0.5f}, {1.0f, 1.0f, 1.0f}, {0.0f, 0.0f, 1.0f}}, // Лево-верх

            // --- 2. Задняя грань (Нормаль направлена по оси -Z) ---
            {{-0.5f, -0.5f, -0.5f}, {1.0f, 1.0f, 1.0f}, {0.0f, 0.0f, -1.0f}},
            {{-0.5f,  0.5f, -0.5f}, {1.0f, 1.0f, 1.0f}, {0.0f, 0.0f, -1.0f}},
            {{ 0.5f,  0.5f, -0.5f}, {1.0f, 1.0f, 1.0f}, {0.0f, 0.0f, -1.0f}},
            {{ 0.5f, -0.5f, -0.5f}, {1.0f, 1.0f, 0.0f}, {0.0f, 0.0f, -1.0f}},

            // --- 3. Левая грань (Нормаль направлена по оси -X) ---
            {{-0.5f, -0.5f, -0.5f}, {1.0f, 1.0f, 1.0f}, {-1.0f, 0.0f, 0.0f}},
            {{-0.5f, -0.5f,  0.5f}, {1.0f, 1.0f, 1.0f}, {-1.0f, 0.0f, 0.0f}},
            {{-0.5f,  0.5f,  0.5f}, {1.0f, 1.0f, 1.0f}, {-1.0f, 0.0f, 0.0f}},
            {{-0.5f,  0.5f, -0.5f}, {1.0f, 1.0f, 1.0f}, {-1.0f, 0.0f, 0.0f}},

            // --- 4. Правая грань (Нормаль направлена по оси +X) ---
            {{ 0.5f, -0.5f, -0.5f}, {1.0f, 1.0f, 1.0f}, {1.0f, 0.0f, 0.0f}},
            {{ 0.5f,  0.5f, -0.5f}, {1.0f, 1.0f, 1.0f}, {1.0f, 0.0f, 0.0f}},
            {{ 0.5f,  0.5f,  0.5f}, {1.0f, 1.0f, 1.0f}, {1.0f, 0.0f, 0.0f}},
            {{ 0.5f, -0.5f,  0.5f}, {1.0f, 1.0f, 1.0f}, {1.0f, 0.0f, 0.0f}},

            // --- 5. Верхняя грань (Нормаль направлена по оси +Y) ---
            {{-0.5f,  0.5f, -0.5f}, {1.0f, 1.0f, 1.0f}, {0.0f, 1.0f, 0.0f}},
            {{-0.5f,  0.5f,  0.5f}, {1.0f, 1.0f, 1.0f}, {0.0f, 1.0f, 0.0f}},
            {{ 0.5f,  0.5f,  0.5f}, {1.0f, 1.0f, 1.0f}, {0.0f, 1.0f, 0.0f}},
            {{ 0.5f,  0.5f, -0.5f}, {1.0f, 1.0f, 1.0f}, {0.0f, 1.0f, 0.0f}},

            // --- 6. Нижняя грань (Нормаль направлена по оси -Y) ---
            {{-0.5f, -0.5f, -0.5f}, {1.0f, 1.0f, 1.0f}, {0.0f, -1.0f, 0.0f}},
            {{ 0.5f, -0.5f, -0.5f}, {1.0f, 1.0f, 1.0f}, {0.0f, -1.0f, 0.0f}},
            {{ 0.5f, -0.5f,  0.5f}, {1.0f, 1.0f, 1.0f}, {0.0f, -1.0f, 0.0f}},
            {{-0.5f, -0.5f,  0.5f}, {1.0f, 1.0f, 1.0f}, {0.0f, -1.0f, 0.0f}}
        };

        // Порядок сборки треугольников с учетом новых индексов вершин
        const uint32_t indices[] = {
            0,  1,  2,   2,  3,  0,  // Передняя
            4,  5,  6,   6,  7,  4,  // Задняя
            8,  9,  10,  10, 11, 8,  // Левая
            12, 13, 14,  14, 15, 12, // Правая
            16, 17, 18,  18, 19, 16, // Верхняя
            20, 21, 22,  22, 23, 20  // Нижняя
        };
        index_count = sizeof(indices) / sizeof(indices[0]);
        index_count = sizeof(indices) / sizeof(indices[0]); // Размер массива

        // СОЗДАНИЕ ВЕРШИННОГО БУФЕРА
        VkBufferCreateInfo vertex_buffer_info = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = sizeof(vertices),
            .usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, // говорим, что здесь вершины
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE, // означает, что доступ к этому буферу будет иметь только одна конкретная очередь команд видеокарты
        };

        VmaAllocationCreateInfo vertex_alloc_info = {
            .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT, // Память проецируемая и оптимизирована под последовательную запись со стороны процессора
            .usage = VMA_MEMORY_USAGE_AUTO,
        };

        if (vmaCreateBuffer(graph_context.allocator, &vertex_buffer_info, &vertex_alloc_info,
                            &vk_vertex_buffer, &vk_vertex_buffer_allocation, nullptr) != VK_SUCCESS) {
            std::cerr << "Failed to create vertex buffer\n";
            return false;
        }

        // Копируем данные вершин в память GPU 
        Vertex* vertex_buffer_memory = nullptr;
        vmaMapMemory(graph_context.allocator, vk_vertex_buffer_allocation, (void**)&vertex_buffer_memory);
        memcpy(vertex_buffer_memory, vertices, sizeof(vertices));
        vmaUnmapMemory(graph_context.allocator, vk_vertex_buffer_allocation);

        // СОЗДАНИЕ ИНДЕКСНОГО БУФЕРА
        VkBufferCreateInfo index_buffer_info = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = sizeof(indices),
            .usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };

        VmaAllocationCreateInfo index_alloc_info = {
            .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
            .usage = VMA_MEMORY_USAGE_AUTO,
        };

        if (vmaCreateBuffer(graph_context.allocator, &index_buffer_info, &index_alloc_info,
                            &vk_index_buffer, &vk_index_buffer_allocation, nullptr) != VK_SUCCESS) {
            std::cerr << "Failed to create index buffer\n";
            return false;
        }

        // Копируем данные индексов в память GPU
        uint32_t* index_buffer_memory = nullptr;
        vmaMapMemory(graph_context.allocator, vk_index_buffer_allocation, (void**)&index_buffer_memory);
        memcpy(index_buffer_memory, indices, sizeof(indices));
        vmaUnmapMemory(graph_context.allocator, vk_index_buffer_allocation);

        // СОЗДАНИЕ BUFFER-РЕСУРСОВ НА GPU (Для Сцены и для Модели)
        VmaAllocationCreateInfo alloc_info = {
            .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
            .usage = VMA_MEMORY_USAGE_AUTO,
        };

        // Буфер Сцены (SceneUniforms)
        VkBufferCreateInfo scene_buffer_info = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = sizeof(SceneUniforms),
            .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE
        };
        if (vmaCreateBuffer(graph_context.allocator, &scene_buffer_info, &alloc_info, 
                            &vk_scene_buffer, &vk_scene_buffer_allocation, nullptr) != VK_SUCCESS) {
            return false;
        }
        vmaMapMemory(graph_context.allocator, vk_scene_buffer_allocation, &vk_scene_buffer_memory);

        // Буфер Модели (ModelUniforms)
        VkBufferCreateInfo model_buffer_info = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = sizeof(ModelUniforms),
            .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE
        };
        if (vmaCreateBuffer(graph_context.allocator, &model_buffer_info, &alloc_info, 
                            &vk_model_buffer, &vk_model_buffer_allocation, nullptr) != VK_SUCCESS) {
            return false;
        }
        vmaMapMemory(graph_context.allocator, vk_model_buffer_allocation, &vk_model_buffer_memory);

        // Создание Storage-буфера для точечного света
        VkBufferCreateInfo point_buffer_info = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = sizeof(PointLight) * MAX_LIGHTS,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE
        };
        if (vmaCreateBuffer(graph_context.allocator, &point_buffer_info, &alloc_info, 
                            &vk_point_light_buffer, &vk_point_light_allocation, nullptr) != VK_SUCCESS) {
            return false;
        }
        vmaMapMemory(graph_context.allocator, vk_point_light_allocation, &vk_point_light_memory);

        // Создание Storage-буфера для прожекторов
        VkBufferCreateInfo spot_buffer_info = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = sizeof(SpotLight) * MAX_LIGHTS,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE
        };
        if (vmaCreateBuffer(graph_context.allocator, &spot_buffer_info, &alloc_info, 
                            &vk_spot_light_buffer, &vk_spot_light_allocation, nullptr) != VK_SUCCESS) {
            return false;
        }
        vmaMapMemory(graph_context.allocator, vk_spot_light_allocation, &vk_spot_light_memory);


        // СОЗДАНИЕ МАКЕТОВ ДЕСКРИПТОРОВ (Layouts)
        // Макет для Набора №0 (Сцена)
        VkDescriptorSetLayoutBinding scene_binding[3] = {
            {
                .binding = 0,
                .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT
            },
            {
                .binding = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // SSBO для точечного света
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT 
            },
            {
                .binding = 2,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // SSBO для прожекторов
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT
            }
        };
        VkDescriptorSetLayoutCreateInfo scene_layout_info = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 3,
            .pBindings = scene_binding
        };
        if (vkCreateDescriptorSetLayout(device, &scene_layout_info, nullptr, &vk_layout_scene) != VK_SUCCESS) {
            return false;
        }

        // Макет для Набора №1 (Модель)
        VkDescriptorSetLayoutBinding model_binding = {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT
        };
        VkDescriptorSetLayoutCreateInfo model_layout_info = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 1,
            .pBindings = &model_binding
        };
        if (vkCreateDescriptorSetLayout(device, &model_layout_info, nullptr, &vk_layout_model) != VK_SUCCESS) {
            return false;
        }

        // СОЗДАНИЕ ПУЛА И ВЫДЕЛЕНИЕ НАБОРОВ (Sets)
        // Нам нужно выделить 2 Uniform-буфера под 2 дескрипторных набора
        VkDescriptorPoolSize pool_sizes[] = {
            { .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 2 },
            { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 2 } 
        };

        VkDescriptorPoolCreateInfo pool_info = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets = 2, 
            .poolSizeCount = 2,
            .pPoolSizes = pool_sizes
        };
        if (vkCreateDescriptorPool(device, &pool_info, nullptr, &vk_descriptor_pool) != VK_SUCCESS) {
            return false;
        }

        // Выделяем Set 0 (Сцена)
        VkDescriptorSetAllocateInfo scene_set_alloc = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = vk_descriptor_pool,
            .descriptorSetCount = 1,
            .pSetLayouts = &vk_layout_scene
        };
        if (vkAllocateDescriptorSets(device, &scene_set_alloc, &vk_set_scene) != VK_SUCCESS) {
            return false;
        }

        // Выделяем Set 1 (Модель)
        VkDescriptorSetAllocateInfo model_set_alloc = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = vk_descriptor_pool,
            .descriptorSetCount = 1,
            .pSetLayouts = &vk_layout_model
        };
        if (vkAllocateDescriptorSets(device, &model_set_alloc, &vk_set_model) != VK_SUCCESS) {
            return false;
        }

        // СВЯЗЫВАНИЕ БУФЕРОВ С ДЕСКРИПТОРАМИ (Update Descriptor Sets)
        VkDescriptorBufferInfo scene_buf_info = { .buffer = vk_scene_buffer, .offset = 0, .range = sizeof(SceneUniforms) };
        VkDescriptorBufferInfo model_buf_info = { .buffer = vk_model_buffer, .offset = 0, .range = sizeof(ModelUniforms) };
        // Описываем области памяти для новых Storage-буферов
        VkDescriptorBufferInfo point_light_buf_info = { .buffer = vk_point_light_buffer, .offset = 0, .range = sizeof(PointLight) * MAX_LIGHTS };
        VkDescriptorBufferInfo spot_light_buf_info = { .buffer = vk_spot_light_buffer, .offset = 0, .range = sizeof(SpotLight) * MAX_LIGHTS };

        VkWriteDescriptorSet descriptor_writes[4] = {
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = vk_set_scene,
                .dstBinding = 0,
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                .pBufferInfo = &scene_buf_info
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = vk_set_scene,
                .dstBinding = 1, // binding = 1 для точечного света
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .pBufferInfo = &point_light_buf_info
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = vk_set_scene,
                .dstBinding = 2, // binding = 2 для прожекторов
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .pBufferInfo = &spot_light_buf_info
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = vk_set_model,
                .dstBinding = 0,
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                .pBufferInfo = &model_buf_info
            }
        };
        vkUpdateDescriptorSets(device, 4, descriptor_writes, 0, nullptr);

        // НАСТРОЙКА КОНВЕЙЕРА 
        // Загрузка шейдеров 
        VkShaderModule vert_module = loadShaderModule("shaders/shader.vert.spv", device);
        VkShaderModule frag_module = loadShaderModule("shaders/shader.frag.spv", device);

        if (vert_module == VK_NULL_HANDLE || frag_module == VK_NULL_HANDLE) {
            std::cerr << "Failed to load shader modules\n";
            return false;
        }

        VkPipelineShaderStageCreateInfo stage_infos[2] = {
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_VERTEX_BIT,
                .module = vert_module,
                .pName = "main",
            },
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
                .module = frag_module,
                .pName = "main",
            }
        };

        // Описание формата вершин 
        VkVertexInputBindingDescription vertex_bindings[] = {
            {
                .binding = 0,
                .stride = sizeof(Vertex),
                .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
            }
        };

        VkVertexInputAttributeDescription vertex_attributes[] = {
            {
                .location = 0,
                .binding = 0,
                .format = VK_FORMAT_R32G32B32_SFLOAT, // 3 float для позиции (X,Y,Z)
                .offset = offsetof(Vertex, position),
            },
            {
                .location = 1,
                .binding = 0,
                .format = VK_FORMAT_R32G32B32_SFLOAT, // 3 float для цвета (R,G,B)
                .offset = offsetof(Vertex, color),
            },
            {
                .location = 2,
                .binding = 0,
                .format = VK_FORMAT_R32G32B32_SFLOAT, // Нормаль (vec3) — ДОБАВЛЕНО ДЛЯ ЛР2
                .offset = offsetof(Vertex, normal),
            }
        };

        VkPipelineVertexInputStateCreateInfo vertex_input_state{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            .vertexBindingDescriptionCount = 1,
            .pVertexBindingDescriptions = vertex_bindings,
            .vertexAttributeDescriptionCount = 3,
            .pVertexAttributeDescriptions = vertex_attributes,
        };

        // Топология - сборка треугольников
        VkPipelineInputAssemblyStateCreateInfo assembly_state_info{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        };

        // Зона рисования
        VkPipelineViewportStateCreateInfo viewport_info{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            .viewportCount = 1,
            .scissorCount = 1,
        };

        VkPipelineRasterizationStateCreateInfo raster_info{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .polygonMode = VK_POLYGON_MODE_FILL,
            .cullMode = VK_CULL_MODE_NONE, // Ставим NONE, чтобы куб не исчезал при повороте
            .frontFace = VK_FRONT_FACE_CLOCKWISE,
            .lineWidth = 1.0f,
        };

        VkPipelineMultisampleStateCreateInfo sample_info{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
        };

        VkPipelineDepthStencilStateCreateInfo depth_info{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
            .depthTestEnable = VK_TRUE,
            .depthWriteEnable = VK_TRUE,
            .depthCompareOp = VK_COMPARE_OP_LESS,
        };

        VkPipelineColorBlendAttachmentState attachment_info{
            .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
        };
        VkPipelineColorBlendStateCreateInfo blend_info{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            .attachmentCount = 1,
            .pAttachments = &attachment_info
        };

        const VkDynamicState dynamic_states[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
        VkPipelineDynamicStateCreateInfo dynamic_state = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
            .dynamicStateCount = 2,
            .pDynamicStates = dynamic_states,
        };
        // Создаем массив из двух макетов наборов дескрипторов
        VkDescriptorSetLayout layouts[] = { vk_layout_scene, vk_layout_model };

        // Передаем наш макет дескрипторов в конвейер 
        VkPipelineLayoutCreateInfo layout_info = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 2,
            .pSetLayouts = layouts
        };
        if (vkCreatePipelineLayout(device, &layout_info, nullptr, &vk_pipeline_layout) != VK_SUCCESS) {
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
            .renderPass = graph_context.render_pass,
            .subpass = 0,
        };

        if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pipeline_create_info, nullptr, &vk_pipeline) != VK_SUCCESS) {
            return false;
        }

        // Удаляем временные модули шейдеров
        vkDestroyShaderModule(device, vert_module, nullptr);
        vkDestroyShaderModule(device, frag_module, nullptr);

        // СОЗДАНИЕ ВТОРОГО КОНВЕЙЕРА ДЛЯ СВЕТЯЩИХСЯ МАРКЕРОВ ЛАМП
        VkShaderModule marker_vert = loadShaderModule("shaders/marker.vert.spv", device);
        VkShaderModule marker_frag = loadShaderModule("shaders/marker.frag.spv", device);

        if (marker_vert != VK_NULL_HANDLE && marker_frag != VK_NULL_HANDLE) {
            VkPipelineShaderStageCreateInfo marker_stages[2] = {
                {
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    .stage = VK_SHADER_STAGE_VERTEX_BIT,
                    .module = marker_vert,
                    .pName = "main"
                },
                {
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
                    .module = marker_frag,
                    .pName = "main"
                }
            };

            // Описываем Push-константы для быстрой передачи матрицы и цвета лампочки
            VkPushConstantRange push_constant_range = {
                .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                .offset = 0,
                .size = sizeof(MarkerPushConstants)
            };

            // Маркеру нужен только Set 0 (матрицы Scene/камеры) и Push-константы
            VkDescriptorSetLayout marker_layouts[] = { vk_layout_scene };

            VkPipelineLayoutCreateInfo marker_layout_info = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                .setLayoutCount = 1,
                .pSetLayouts = marker_layouts,
                .pushConstantRangeCount = 1,
                .pPushConstantRanges = &push_constant_range
            };
            vkCreatePipelineLayout(device, &marker_layout_info, nullptr, &vk_marker_pipeline_layout);

            // Настраиваем формат вершин (для маркеров используем только координаты, локация 0)
            VkVertexInputAttributeDescription marker_attribute = {
                .location = 0,
                .binding = 0,
                .format = VK_FORMAT_R32G32B32_SFLOAT,
                .offset = offsetof(Vertex, position)
            };

            VkPipelineVertexInputStateCreateInfo marker_vertex_input{
                .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
                .vertexBindingDescriptionCount = 1,
                .pVertexBindingDescriptions = vertex_bindings, // Переиспользуем шаг основного куба
                .vertexAttributeDescriptionCount = 1,
                .pVertexAttributeDescriptions = &marker_attribute
            };

            VkGraphicsPipelineCreateInfo marker_pipeline_info = pipeline_create_info; // Копируем общие настройки глубины/ввода
            marker_pipeline_info.stageCount = 2;
            marker_pipeline_info.pStages = marker_stages;
            marker_pipeline_info.pVertexInputState = &marker_vertex_input;
            marker_pipeline_info.layout = vk_marker_pipeline_layout;

            if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &marker_pipeline_info, nullptr, &vk_marker_pipeline) != VK_SUCCESS) {
                std::cerr << "Failed to create marker graphics pipeline\n";
            }

            vkDestroyShaderModule(device, marker_vert, nullptr);
            vkDestroyShaderModule(device, marker_frag, nullptr);
        } else {
            std::cerr << "Failed to load marker shader modules. Check if they are compiled!\n";
        }

        return true;
    }

    void shutdown() {
        auto& graph_context = graphics::internal::context;
        VkDevice device = graph_context.device;
        // Ожидаем завершения всех текущих операций на видеокарте перед удалением ресурсов
        vkQueueWaitIdle(graph_context.graphics_queue);

        // УДАЛЕНИЕ РЕСУРСОВ КОНВЕЙЕРА МАРКЕРОВ 
        if (vk_marker_pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(device, vk_marker_pipeline, nullptr);
            vk_marker_pipeline = VK_NULL_HANDLE;
        }
        if (vk_marker_pipeline_layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device, vk_marker_pipeline_layout, nullptr);
            vk_marker_pipeline_layout = VK_NULL_HANDLE;
        }
        // Освобождаем ресурсы Storage-буферов ламп
        if (vk_point_light_memory != nullptr) {
            vmaUnmapMemory(graph_context.allocator, vk_point_light_allocation);
            vk_point_light_memory = nullptr;
        }
        if (vk_point_light_buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(graph_context.allocator, vk_point_light_buffer, vk_point_light_allocation);
            vk_point_light_buffer = VK_NULL_HANDLE;
        }

        if (vk_spot_light_memory != nullptr) {
            vmaUnmapMemory(graph_context.allocator, vk_spot_light_allocation);
            vk_spot_light_memory = nullptr;
        }
        if (vk_spot_light_buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(graph_context.allocator, vk_spot_light_buffer, vk_spot_light_allocation);
            vk_spot_light_buffer = VK_NULL_HANDLE;
        }

        // Анмаппинг и уничтожение буфера данных Сцены (Set 0)
        if (vk_scene_buffer_memory != nullptr) {
            vmaUnmapMemory(graph_context.allocator, vk_scene_buffer_allocation);
            vk_scene_buffer_memory = nullptr;
        }
        if (vk_scene_buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(graph_context.allocator, vk_scene_buffer, vk_scene_buffer_allocation);
            vk_scene_buffer = VK_NULL_HANDLE;
        }

        // Анмаппинг и уничтожение буфера данных Модели (Set 1)
        if (vk_model_buffer_memory != nullptr) {
            vmaUnmapMemory(graph_context.allocator, vk_model_buffer_allocation);
            vk_model_buffer_memory = nullptr;
        }
        if (vk_model_buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(graph_context.allocator, vk_model_buffer, vk_model_buffer_allocation);
            vk_model_buffer = VK_NULL_HANDLE;
        }

        // Уничтожение дескрипторного пула (автоматически освобождает выделенные Set 0 и Set 1)
        if (vk_descriptor_pool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(device, vk_descriptor_pool, nullptr);
            vk_descriptor_pool = VK_NULL_HANDLE;
        }

        // Уничтожение макетов дескрипторов (Layouts)
        if (vk_layout_scene != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device, vk_layout_scene, nullptr);
            vk_layout_scene = VK_NULL_HANDLE;
        }
        if (vk_layout_model != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device, vk_layout_model, nullptr);
            vk_layout_model = VK_NULL_HANDLE;
        }

        // Уничтожение графического конвейера и его структуры разметки (Layout)
        if (vk_pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(device, vk_pipeline, nullptr);
            vk_pipeline = VK_NULL_HANDLE;
        }
        if (vk_pipeline_layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device, vk_pipeline_layout, nullptr);
            vk_pipeline_layout = VK_NULL_HANDLE;
        }

        // Уничтожение геометрии объекта (Индексный и Вершинный буферы куба)
        if (vk_index_buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(graph_context.allocator, vk_index_buffer, vk_index_buffer_allocation);
            vk_index_buffer = VK_NULL_HANDLE;
        }
        if (vk_vertex_buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(graph_context.allocator, vk_vertex_buffer, vk_vertex_buffer_allocation);
            vk_vertex_buffer = VK_NULL_HANDLE;
        }
    }


   void update([[maybe_unused]] double time) {
    if (ImGui::Begin("Управление 3D Сценой")) {
        ImGui::Checkbox("Включить перспективную проекцию", &is_perspective_mode);
        ImGui::Checkbox("Показывать маркеры источников света", &show_light_markers);
        ImGui::SliderFloat("Камера: Поворот (Yaw)", &camera_yaw, -360.0f, 360.0f);
        ImGui::SliderFloat("Камера: Наклон (Pitch)", &camera_pitch, -89.0f, 89.0f);
        ImGui::Separator();

        ImGui::Text("Настройки Камеры:");
        ImGui::SliderFloat3("Позиция камеры", &camera_pos.x, -10.0f, 10.0f);
        ImGui::SliderFloat("Угол обзора (FOV)", &camera_fov, 10.0f, 90.0f);
        ImGui::Separator();

        ImGui::Text("Настройки материала куба (Блинн-Фонг):");
        ImGui::ColorEdit3("Альбедо (Основной цвет)", mat_albedo);
        ImGui::ColorEdit3("Цвет зеркального блика", mat_specular);
        ImGui::SliderFloat("Коэффициент блеска (Alpha)", &mat_shininess, 1.0f, 256.0f);
        ImGui::Separator();

        ImGui::Text("Глобальный направленный свет (Солнце):");
        ImGui::SliderFloat3("Направление солнца", dir_light_direction, -1.0f, 1.0f);
        ImGui::ColorEdit3("Цвет солнца", dir_light_color);
        ImGui::ColorEdit3("Цвет фонового света (Ambient)", ambient_color);
        ImGui::Separator();

        ImGui::Text("Ручное смещение позиции куба:");
        ImGui::SliderFloat("Смещение X", &pos_offset[0], -5.0f, 5.0f);
        ImGui::SliderFloat("Смещение Y", &pos_offset[1], -5.0f, 5.0f);
        
        ImGui::Text("Ручной поворот куба:");
        ImGui::SliderFloat("Поворот X", &rot_offset[0], -3.14f, 3.14f);
        ImGui::SliderFloat("Поворот Y", &rot_offset[1], -3.14f, 3.14f);

        ImGui::Text("Ручное масштабирование куба:");
        ImGui::SliderFloat("Масштаб X", &scale_factor[0], 0.1f, 3.0f);
        ImGui::SliderFloat("Масштаб Y", &scale_factor[1], 0.1f, 3.0f);
        ImGui::SliderFloat("Масштаб Z", &scale_factor[2], 0.1f, 3.0f);
        ImGui::Separator();

        // ИНТЕРФЕЙС УПРАВЛЕНИЯ ТОЧЕЧНЫМИ ИСТОЧНИКАМИ (POINT LIGHTS)
        ImGui::Text("Точечные источники (Лампочки): %d / %d", (int)point_lights.size(), MAX_LIGHTS);
        if (point_lights.size() < MAX_LIGHTS) {
            if (ImGui::Button("Добавить лампочку (+)", ImVec2(-1, 0))) {
                PointLight new_light{};
                new_light.position = glm::vec4(0.0f, 1.0f, 1.0f, 1.0f);
                new_light.color = glm::vec4(1.0f, 1.0f, 1.0f, 1.0f); 
                new_light.atten = glm::vec4(1.0f, 0.09f, 0.032f, 0.0f); 
                point_lights.push_back(new_light);
            }
        }

        for (size_t i = 0; i < point_lights.size(); ++i) {
            ImGui::PushID(static_cast<int>(i + 1000));
            char label[64];
            std::snprintf(label, sizeof(label), "Лампочка #%d", (int)i);
            if (ImGui::CollapsingHeader(label)) {
                ImGui::SliderFloat3("Позиция в мире", &point_lights[i].position.x, -5.0f, 5.0f);
                
                float col[3] = { point_lights[i].color.x, point_lights[i].color.y, point_lights[i].color.z };
                if (ImGui::ColorEdit3("Цвет света", col)) {
                    point_lights[i].color.x = col[0];
                    point_lights[i].color.y = col[1];
                    point_lights[i].color.z = col[2];
                }
                ImGui::SliderFloat("Интенсивность яркости", &point_lights[i].color.w, 0.0f, 10.0f);
                
                ImGui::Text("Коэффициенты затухания света (Const, Linear, Quad):");
                ImGui::SliderFloat3("Параметры затухания", &point_lights[i].atten.x, 0.0f, 2.0f);

                if (ImGui::Button("Удалить источник", ImVec2(-1, 0))) {
                    point_lights.erase(point_lights.begin() + i);
                    ImGui::PopID();
                    break;
                }
            }
            ImGui::PopID();
        }
        ImGui::Separator();

        // ИНТЕРФЕЙС УПРАВЛЕНИЯ ПРОЖЕКТОРАМИ (SPOT LIGHTS)
        ImGui::Text("Прожекторы (Фонарики): %d / %d", (int)spot_lights.size(), MAX_LIGHTS);
        if (spot_lights.size() < MAX_LIGHTS) {
            if (ImGui::Button("Добавить прожектор (+)", ImVec2(-1, 0))) {
                SpotLight new_spot{};
                new_spot.position = glm::vec4(0.0f, 2.0f, 0.0f, 1.0f);
                new_spot.direction = glm::vec4(0.0f, -1.0f, 0.0f, 0.0f); 
                new_spot.color = glm::vec4(1.0f, 1.0f, 0.8f, 1.0f);     
                new_spot.atten = glm::vec4(1.0f, 0.09f, 0.032f, 0.0f);
                new_spot.angles = glm::vec4(glm::cos(glm::radians(15.0f)), glm::cos(glm::radians(25.0f)), 0.0f, 0.0f);
                spot_lights.push_back(new_spot);
            }
        }

        for (size_t i = 0; i < spot_lights.size(); ++i) {
            ImGui::PushID(static_cast<int>(i + 2000));
            char label[64];
            std::snprintf(label, sizeof(label), "Прожектор #%d", (int)i);
            if (ImGui::CollapsingHeader(label)) {
                ImGui::SliderFloat3("Позиция в мире", &spot_lights[i].position.x, -5.0f, 5.0f);
                ImGui::SliderFloat3("Направление луча", &spot_lights[i].direction.x, -1.0f, 1.0f);
                
                float col[3] = { spot_lights[i].color.x, spot_lights[i].color.y, spot_lights[i].color.z };
                if (ImGui::ColorEdit3("Цвет луча", col)) {
                    spot_lights[i].color.x = col[0];
                    spot_lights[i].color.y = col[1];
                    spot_lights[i].color.z = col[2];
                }
                ImGui::SliderFloat("Интенсивность яркости", &spot_lights[i].color.w, 0.0f, 10.0f);
                ImGui::SliderFloat3("Параметры затухания", &spot_lights[i].atten.x, 0.0f, 2.0f);

                float inner_deg = glm::degrees(glm::acos(spot_lights[i].angles.x));
                float outer_deg = glm::degrees(glm::acos(spot_lights[i].angles.y));
                if (ImGui::SliderFloat("Внутренний угол (град)", &inner_deg, 1.0f, 89.0f)) {
                    spot_lights[i].angles.x = glm::cos(glm::radians(inner_deg));
                }
                if (ImGui::SliderFloat("Внешний угол (град)", &outer_deg, inner_deg, 90.0f)) {
                    spot_lights[i].angles.y = glm::cos(glm::radians(outer_deg));
                }

                if (ImGui::Button("Удалить прожектор", ImVec2(-1, 0))) {
                    spot_lights.erase(spot_lights.begin() + i);
                    ImGui::PopID();
                    break;
                }
            }
            ImGui::PopID();
        }
    }
    ImGui::End();

    // РАСЧЕТ НАПРАВЛЕНИЯ ВЗГЛЯДА КАМЕРЫ 
    glm::vec3 front;
    front.x = cos(glm::radians(camera_yaw)) * cos(glm::radians(camera_pitch));
    front.y = sin(glm::radians(camera_pitch));
    front.z = sin(glm::radians(camera_yaw)) * cos(glm::radians(camera_pitch));
    camera_front = glm::normalize(front);

    // Камера летит по camera_pos и смотрит строго перед собой в направлении camera_front
    glm::mat4 view = glm::lookAt(camera_pos, camera_pos + camera_front, camera_up);

    // ВЫЧИСЛЕНИЕ МАТРИЦЫ ПРОЕКЦИИ (PROJECTION) С УЧЕТОМ VULKAN
    auto& graph_context = graphics::internal::context;
    float width = static_cast<float>(graph_context.swapchain_extent.width);
    float height = static_cast<float>(graph_context.swapchain_extent.height);
    float aspect = (height > 0.0f) ? (width / height) : 1.0f;

    glm::mat4 proj = glm::mat4(1.0f);
    if (is_perspective_mode) {
        proj = glm::perspective(glm::radians(camera_fov), aspect, 0.1f, 100.0f);
    } else {
        // Уменьшим ortho_size до 2.0f, чтобы куб не становился слишком крошечным
        float ortho_size = 2.0f; 
        proj = glm::ortho(-ortho_size * aspect, ortho_size * aspect, -ortho_size, ortho_size, 0.1f, 100.0f);
    }
    
    // Единый и самый надежный способ инверсии оси Y под требования Vulkan для любой матрицы GLM:
    proj[1][1] *= -1.0f; 

    // МАТРИЦА МОДЕЛИ
    glm::mat4 model = glm::mat4(1.0f);
    model = glm::translate(model, glm::vec3(pos_offset[0], pos_offset[1], 0.0f));
    model = glm::rotate(model, rot_offset[0], glm::vec3(1.0f, 0.0f, 0.0f));
    model = glm::rotate(model, rot_offset[1], glm::vec3(0.0f, 1.0f, 0.0f));
    model = glm::scale(model, glm::vec3(scale_factor[0], scale_factor[1], scale_factor[2]));

    // СИНХРОНИЗАЦИЯ С GPU БУФЕРАМИ
    // Упаковка данных Сцены (Descriptor Set 0)
    SceneUniforms scene_ubo{};
    scene_ubo.view_projection = proj * view;
    scene_ubo.camera_position = glm::vec4(camera_pos, 1.0f);
    scene_ubo.ambient = glm::vec4(glm::make_vec3(ambient_color), 1.0f);
    
    // Извлекаем нормализованный вектор направления солнца
    glm::vec3 sun_dir = glm::vec3(dir_light_direction[0], dir_light_direction[1], dir_light_direction[2]);
    if (glm::length(sun_dir) > 0.001f) {
        sun_dir = glm::normalize(sun_dir);
    }
    scene_ubo.light_direction = glm::vec4(sun_dir, 0.0f);
    scene_ubo.light_color_intensity = glm::vec4(glm::make_vec3(dir_light_color), 1.0f); // Интенсивность = 1.0
    scene_ubo.light_counts = glm::uvec4(
        static_cast<uint32_t>(point_lights.size()), // X — число точечных ламп
        static_cast<uint32_t>(spot_lights.size()),  // Y — число прожекторов
        0, 
        0
    );
    if (vk_scene_buffer_memory) {
        std::memcpy(vk_scene_buffer_memory, &scene_ubo, sizeof(SceneUniforms));
    }

    // Упаковка данных Модели (Descriptor Set 1)
    ModelUniforms model_ubo{};
    model_ubo.model = model;
    model_ubo.color = glm::vec4(glm::make_vec3(mat_albedo), 1.0f);
    model_ubo.specular_shininess = glm::vec4(glm::make_vec3(mat_specular), mat_shininess);

    if (vk_model_buffer_memory) {
        std::memcpy(vk_model_buffer_memory, &model_ubo, sizeof(ModelUniforms));
    }
        if (vk_point_light_memory && !point_lights.empty()) {
        std::memcpy(vk_point_light_memory, point_lights.data(), sizeof(PointLight) * point_lights.size());
    }
        if (vk_spot_light_memory && !spot_lights.empty()) {
        std::memcpy(vk_spot_light_memory, spot_lights.data(), sizeof(SpotLight) * spot_lights.size());
    }
}


    void render(const graphics::internal::FrameData& fd) {
        if (fd.command_buffer == VK_NULL_HANDLE || vk_pipeline == VK_NULL_HANDLE) {
            return;
        }

        auto& graph_context = graphics::internal::context;

        // Очищаем и начинаем запись командного буфера
        vkResetCommandBuffer(fd.command_buffer, 0);

        VkCommandBufferBeginInfo command_buffer_begin = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        vkBeginCommandBuffer(fd.command_buffer, &command_buffer_begin);

        // Настраиваем очистку экрана 
        VkClearValue clear_values[2];
        clear_values[0].color = { .float32 = { 0.15f, 0.15f, 0.15f, 1.0f } }; // Серый фон
        clear_values[1].depthStencil = { .depth = 1.0f, .stencil = 0 };

        VkRenderPassBeginInfo render_pass_begin = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = graph_context.render_pass,
            .framebuffer = fd.framebuffer,
            .renderArea = { .offset = {0, 0}, .extent = graph_context.swapchain_extent },
            .clearValueCount = 2,
            .pClearValues = clear_values,
        };

        // Начинаем рендер-проход
        vkCmdBeginRenderPass(fd.command_buffer, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);

        // Задаем динамические размеры окна
        VkViewport viewport = {
            .x = 0.0f,
            .y = 0.0f,
            .width = static_cast<float>(graph_context.swapchain_extent.width),
            .height = static_cast<float>(graph_context.swapchain_extent.height),
            .minDepth = 0.0f,
            .maxDepth = 1.0f,
        };

        VkRect2D scissor = {
            .offset = {0, 0},
            .extent = graph_context.swapchain_extent
        };

        vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
        vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

        // Активируем графический конвейер 
        vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, vk_pipeline);

        //  Объединяем оба набора (Сцена Set=0 и Модель Set=1) в массив 
        VkDescriptorSet descriptor_sets[] = { vk_set_scene, vk_set_model };
        
        // Связываем оба дескрипторных набора с конвейером
        vkCmdBindDescriptorSets(
            fd.command_buffer, 
            VK_PIPELINE_BIND_POINT_GRAPHICS, 
            vk_pipeline_layout, 
            0,                 // Первый биндящийся набор (set = 0)
            2,                 // Количество привязываемых наборов (set=0 и set=1)
            descriptor_sets,   // Передаем массив 
            0, 
            nullptr
        );
        // Привязываем вершинный и индексный буферы куба
        VkDeviceSize vertex_buffer_offset = 0;
        vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vk_vertex_buffer, &vertex_buffer_offset);
        vkCmdBindIndexBuffer(fd.command_buffer, vk_index_buffer, 0, VK_INDEX_TYPE_UINT32);

        // Вызываем команду отрисовки по индексам
        vkCmdDrawIndexed(fd.command_buffer, index_count, 1, 0, 0, 0);
        // ЦИКЛЫ ОТРИСОВКИ МАРКЕРОВ ТОЧЕЧНЫХ ЛАМП И ПРОЖЕКТОРОВ
        if (show_light_markers && vk_marker_pipeline != VK_NULL_HANDLE) {
            // Активируем второй графический конвейер для ламп
            vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, vk_marker_pipeline);

            // Для маркеров привязываем ТОЛЬКО Set 0 (сцена/камера). Set 1 им не нужен.
            vkCmdBindDescriptorSets(
                fd.command_buffer, 
                VK_PIPELINE_BIND_POINT_GRAPHICS, 
                vk_marker_pipeline_layout, 
                0, 1, &vk_set_scene, 
                0, nullptr
            );

            // Отрисовка точечных ламп 
            for (const auto& light : point_lights) {
                glm::mat4 marker_model = glm::mat4(1.0f);
                // Переносим маркер в физическую точку пространства, где находится лампа
                marker_model = glm::translate(marker_model, glm::vec3(light.position));
                // Уменьшаем куб до размера 0.08f, чтобы он выглядел как аккуратная точка
                marker_model = glm::scale(marker_model, glm::vec3(0.08f));

                MarkerPushConstants push_data{};
                push_data.model = marker_model;
                push_data.color = glm::vec4(glm::vec3(light.color), 1.0f); // Цвет маркера равен цвету лампочки

                // Мгновенно отправляем данные в GPU через Push-константы
                vkCmdPushConstants(
                    fd.command_buffer, 
                    vk_marker_pipeline_layout, 
                    VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 
                    0, sizeof(MarkerPushConstants), &push_data
                );

                // Используем геометрию и индексы базового куба, новая память на GPU не выделяется
                vkCmdDrawIndexed(fd.command_buffer, index_count, 1, 0, 0, 0);
            }

            // Отрисовка прожекторов
            for (const auto& spot : spot_lights) {
                glm::mat4 marker_model = glm::mat4(1.0f);
                marker_model = glm::translate(marker_model, glm::vec3(spot.position));
                marker_model = glm::scale(marker_model, glm::vec3(0.08f));

                MarkerPushConstants push_data{};
                push_data.model = marker_model;
                push_data.color = glm::vec4(glm::vec3(spot.color), 1.0f); 

                vkCmdPushConstants(
                    fd.command_buffer, 
                    vk_marker_pipeline_layout, 
                    VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 
                    0, sizeof(MarkerPushConstants), &push_data
                );

                vkCmdDrawIndexed(fd.command_buffer, index_count, 1, 0, 0, 0);
            }
        }

        // Завершаем рендер-проход и закрываем командный буфер
        vkCmdEndRenderPass(fd.command_buffer);
        vkEndCommandBuffer(fd.command_buffer);

    }
} // namespace application