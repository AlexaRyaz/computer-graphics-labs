#include "application.hpp"
#include <imgui.h>
#include <vector>
#include <iostream>
#include <fstream>


namespace application {

    // Структура вершины
    struct Vertex {
        float position[3]; // X, Y, Z
        float color[3];    // R, G, B
    };
    // Структура для Uniform-буфера 
    struct GlobalUniforms {
        float angleX; // Углы поворота
        float angleY;
        float aspect; // Соотношение сторон (ширина, деленная на длину)
        int isPerspective; // Переключатель между режимами (задание 1)
        float posX; // Координаты центра куба
        float posY;
        float scaleX; // Коэффициенты растяжения куба
        float scaleY;
        float baseColor[3]; // Выбранный цвет из ImGui (задание 4)
        float padding;      // Выравнивание структуры std140 (структура должна быть кратна 16 байтам)
    };

    // Ссылки на области памяти на видеокарте, где хранятся геометрия и порядок сборки треугольников
    // allocation хранят техническую информацию о выделенной памяти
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

    // Буфер в видеопамяти, куда каждый кадр записывается структура GlobalUniforms
    VkBuffer vk_uniform_buffer_global = VK_NULL_HANDLE;
    VmaAllocation vk_uniform_buffer_global_allocation = VK_NULL_HANDLE; 
    void* vk_uniform_buffer_global_memory = nullptr; // Указатель

    VkDescriptorSetLayout vk_descriptor_set_layout = VK_NULL_HANDLE; // Макет дескрипторов
    VkDescriptorPool vk_descriptor_pool = VK_NULL_HANDLE; // Пул дескрипторов для выделения памяти под них
    VkDescriptorSet vk_descriptor_set = VK_NULL_HANDLE; // Набор дескрипторов (связывает буфер с шейдерами)

    float rotation_angle = 0.0f; // Переменная угла поворота
    // Переменные для ползунков интерфейса (задание 2)
    float pos_offset[2] = {0.0f, 0.0f}; // Позиция X, Y
    float rot_offset[2] = {0.0f, 0.0f}; // Поворот X, Y
    float scale_factor[2] = {1.0f, 1.0f}; // Масштаб X, Y
    // Переменные для анимации траектории (задание 3)
    bool is_animated = true;      // Флаг воспроизведения / паузы
    float animation_speed = 1.0f; // Скорость движения по траектории
    float orbit_radius = 0.5f;    // Радиус траектории движения
    float current_anim_time = 0.0f; // Переменная времени для расчета координат
    // Переменная для палитры цвета (задание 4)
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

        // Описываем 8 вершин куба
        const Vertex vertices[] = {
            {{-0.5f, -0.5f, -0.5f}, {1.0f, 0.0f, 0.0f}}, // 0: Красный
            {{ 0.5f, -0.5f, -0.5f}, {0.0f, 1.0f, 0.0f}}, // 1: Зеленый
            {{ 0.5f,  0.5f, -0.5f}, {0.0f, 0.0f, 1.0f}}, // 2: Синий
            {{-0.5f,  0.5f, -0.5f}, {1.0f, 1.0f, 0.0f}}, // 3: Желтый
            {{-0.5f, -0.5f,  0.5f}, {1.0f, 0.0f, 1.0f}}, // 4: Пурпурный
            {{ 0.5f, -0.5f,  0.5f}, {0.0f, 1.0f, 1.0f}}, // 5: Бирюзовый
            {{ 0.5f,  0.5f,  0.5f}, {1.0f, 1.0f, 1.0f}}, // 6: Белый
            {{-0.5f,  0.5f,  0.5f}, {0.0f, 0.0f, 0.0f}}  // 7: Черный
        };

        // Описываем индексы. Образуем грани куба с помощью вершин треугольников
        const uint32_t indices[] = {
            0, 1, 2,  2, 3, 0, // Задняя
            4, 5, 6,  6, 7, 4, // Передняя
            0, 3, 7,  7, 4, 0, // Левая
            1, 5, 6,  6, 2, 1, // Правая
            3, 2, 6,  6, 7, 3, // Верхняя
            0, 1, 5,  5, 4, 0  // Нижняя
        };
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

        // АЛЛОКАЦИЯ UNIFORM БУФЕРА МАТРИЦЫ
        VmaAllocationCreateInfo alloc_info = {
            .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
            .usage = VMA_MEMORY_USAGE_AUTO,
        };

        VkBufferCreateInfo ub_info = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = sizeof(GlobalUniforms),
            .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE
        };
        if (vmaCreateBuffer(graph_context.allocator, &ub_info, &alloc_info, 
                            &vk_uniform_buffer_global, &vk_uniform_buffer_global_allocation, nullptr) != VK_SUCCESS) {
            return false;
        }
        // Постоянно проецируем память, чтобы постоянно обновлять её в update()
        vmaMapMemory(graph_context.allocator, vk_uniform_buffer_global_allocation, &vk_uniform_buffer_global_memory);

        // СОЗДАНИЕ МАКЕТА ДЕСКРИПТОРОВ
        VkDescriptorSetLayoutBinding layout_binding = {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_VERTEX_BIT // Матрица нужна в вершинном шейдере
        };
        VkDescriptorSetLayoutCreateInfo descriptor_layout_info = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 1,
            .pBindings = &layout_binding
        };
        if (vkCreateDescriptorSetLayout(device, &descriptor_layout_info, nullptr, &vk_descriptor_set_layout) != VK_SUCCESS) {
            return false;
        }

        // Выделение памяти на GPU
        VkDescriptorPoolSize pool_size = {
            .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .descriptorCount = 1
        };

        VkDescriptorPoolCreateInfo pool_info = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets = 1,
            .poolSizeCount = 1,
            .pPoolSizes = &pool_size
        };

        if (vkCreateDescriptorPool(device, &pool_info, nullptr, &vk_descriptor_pool) != VK_SUCCESS) {
            std::cerr << "Failed to create descriptor pool\n";
            return false;
        }

        // Создание набора дескрипторов по макету
        VkDescriptorSetAllocateInfo set_alloc_info = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = vk_descriptor_pool,
            .descriptorSetCount = 1,
            .pSetLayouts = &vk_descriptor_set_layout
        };

        if (vkAllocateDescriptorSets(device, &set_alloc_info, &vk_descriptor_set) != VK_SUCCESS) {
            std::cerr << "Failed to allocate descriptor sets\n";
            return false;
        }

        // Связываем Uniform буфер с дескрипторами
        VkDescriptorBufferInfo descriptor_buffer_info = {
            .buffer = vk_uniform_buffer_global,
            .offset = 0,
            .range = sizeof(GlobalUniforms)
        };

        VkWriteDescriptorSet descriptor_write = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = vk_descriptor_set,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .pBufferInfo = &descriptor_buffer_info
        };

        vkUpdateDescriptorSets(device, 1, &descriptor_write, 0, nullptr);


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
            }
        };

        VkPipelineVertexInputStateCreateInfo vertex_input_state{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            .vertexBindingDescriptionCount = 1,
            .pVertexBindingDescriptions = vertex_bindings,
            .vertexAttributeDescriptionCount = 2,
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

        // Передаем наш макет дескрипторов в конвейер 
        VkPipelineLayoutCreateInfo layout_info = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1,
            .pSetLayouts = &vk_descriptor_set_layout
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


        return true;
    }

    void shutdown() {
        auto& graph_context = graphics::internal::context;
        VkDevice device = graph_context.device;

        vkQueueWaitIdle(graph_context.graphics_queue);

        // Освобождаем память Uniform-буфера и дескрипторов
        if (vk_uniform_buffer_global_memory != nullptr) {
            vmaUnmapMemory(graph_context.allocator, vk_uniform_buffer_global_allocation);
            vk_uniform_buffer_global_memory = nullptr;
        }
        if (vk_descriptor_pool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(device, vk_descriptor_pool, nullptr);
            vk_descriptor_pool = VK_NULL_HANDLE;
        }
        if (vk_descriptor_set_layout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device, vk_descriptor_set_layout, nullptr);
            vk_descriptor_set_layout = VK_NULL_HANDLE;
        }
        if (vk_uniform_buffer_global != VK_NULL_HANDLE) {
            vmaDestroyBuffer(graph_context.allocator, vk_uniform_buffer_global, vk_uniform_buffer_global_allocation);
            vk_uniform_buffer_global = VK_NULL_HANDLE;
        }

        // Уничтожаем созданный конвейер куба и его макет
        if (vk_pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(device, vk_pipeline, nullptr);
            vk_pipeline = VK_NULL_HANDLE;
        }
        if (vk_pipeline_layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device, vk_pipeline_layout, nullptr);
            vk_pipeline_layout = VK_NULL_HANDLE;
        }

        // Освобождаем буферы при выходе из программы
        if (vk_index_buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(graph_context.allocator, vk_index_buffer, vk_index_buffer_allocation);
        }
        if (vk_vertex_buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(graph_context.allocator, vk_vertex_buffer, vk_vertex_buffer_allocation);
        }
    }

    void update([[maybe_unused]] double time) {
        if (ImGui::Begin("3D Scene Controller")) {
            ImGui::Checkbox("Enable Perspective Projection", &is_perspective_mode);
            ImGui::Text("Current Projection: %s", is_perspective_mode ? "Perspective (3D Scene)" : "Orthographic (2D Plan)");
            ImGui::Separator();
            
            ImGui::Text("Object Base Color:");
            ImGui::ColorEdit3("Cube Tint", object_color); // Окно выбора цвета

            ImGui::Text("Orbit Animation:");
            if (ImGui::Button(is_animated ? "PAUSE Animation" : "RESUME Animation")) {
                is_animated = !is_animated;
            }
            ImGui::SameLine();
            ImGui::Text("Status: %s", is_animated ? "Moving" : "Frozen");

            ImGui::SliderFloat("Animation Speed", &animation_speed, 0.0f, 3.0f);
            ImGui::SliderFloat("Orbit Radius", &orbit_radius, 0.0f, 1.5f);
            ImGui::Separator();

            // Смещение центра
            ImGui::Text("Manual Position Offset:");
            ImGui::SliderFloat("Offset X", &pos_offset[0], -1.0f, 1.0f); 
            ImGui::SliderFloat("Offset Y", &pos_offset[1], -1.0f, 1.0f); 
            ImGui::Separator();

            // Углы поворота
            ImGui::Text("Object Rotation Angles:");
            ImGui::SliderFloat("Rotation X", &rot_offset[0], -3.14f, 3.14f); 
            ImGui::SliderFloat("Rotation Y", &rot_offset[1], -3.14f, 3.14f); 
            ImGui::Separator();

            // Масштаб куба
            ImGui::Text("Object Scale Factors:");
            ImGui::SliderFloat("Scale X", &scale_factor[0], 0.1f, 3.0f); 
            ImGui::SliderFloat("Scale Y", &scale_factor[1], 0.1f, 3.0f); 
        }
        ImGui::End();

        // Увеличиваем счетсик времени каждый кадр. Шаг умножается на время из ползунка
        if (is_animated) {
            current_anim_time += 0.02f * animation_speed;
        }

        // Увеличиваем угол вращения куба
        if (is_animated) {
            rotation_angle += 0.005f;
        }

        // Орбитальное смещение. Расчет траектории 
        float target_pos_x = pos_offset[0] + cos(current_anim_time) * orbit_radius;
        float target_pos_y = pos_offset[1] + sin(current_anim_time) * orbit_radius;

        // Компенсация растяжения экрана
        auto& graph_context = graphics::internal::context;
        float width = static_cast<float>(graph_context.swapchain_extent.width);
        float height = static_cast<float>(graph_context.swapchain_extent.height);
        float aspect = (height > 0.0f) ? (width / height) : 1.0f;

        // Упаковка данных
        GlobalUniforms ubo{};
        ubo.angleX = rotation_angle + rot_offset[0]; // Авто-вращение + ручной ползунок
        ubo.angleY = rotation_angle + rot_offset[1];
        ubo.aspect = aspect;
        ubo.isPerspective = is_perspective_mode ? 1 : 0;
        // Координаты орбиты
        ubo.posX = target_pos_x;
        ubo.posY = target_pos_y;
        // Масштаб куба
        ubo.scaleX = scale_factor[0];
        ubo.scaleY = scale_factor[1];
        // Копируем выбранный цвет в структуру буфера
        ubo.baseColor[0] = object_color[0];
        ubo.baseColor[1] = object_color[1];
        ubo.baseColor[2] = object_color[2];
        // Отправка на GPU
        if (vk_uniform_buffer_global_memory != nullptr) {
            memcpy(vk_uniform_buffer_global_memory, &ubo, sizeof(GlobalUniforms));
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
        // Связываем дескриптор матрицы с конвейером
        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, vk_pipeline_layout, 0, 1, &vk_descriptor_set, 0, nullptr);

        // Привязываем вершинный и индексный буферы куба
        VkDeviceSize vertex_buffer_offset = 0;
        vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vk_vertex_buffer, &vertex_buffer_offset);
        vkCmdBindIndexBuffer(fd.command_buffer, vk_index_buffer, 0, VK_INDEX_TYPE_UINT32);

        // Вызываем команду отрисовки по индексам
        vkCmdDrawIndexed(fd.command_buffer, index_count, 1, 0, 0, 0);

        // Завершаем рендер-проход и закрываем командный буфер
        vkCmdEndRenderPass(fd.command_buffer);
        vkEndCommandBuffer(fd.command_buffer);

    }
} // namespace application
