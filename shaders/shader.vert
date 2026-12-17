#version 450 core

// Входные атрибуты из буфера вершин (Блок Б)
layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_color;
layout(location = 2) in vec3 in_normal;

// Выходные данные для интерполяции во фрагментный шейдер
layout(location = 0) out vec3 out_world_pos;
layout(location = 1) out vec3 out_color;
layout(location = 2) out vec3 out_normal;

// Набор №0: Глобальные данные сцены (Общие для всех)
layout(std140, set = 0, binding = 0) uniform SceneUniforms {
    mat4 view_projection;
    vec4 camera_position;
    vec4 ambient;
    vec4 light_direction;
    vec4 light_color_intensity;
    uvec4 light_counts;
} scene;

// Набор №1: Индивидуальные данные модели
layout(std140, set = 1, binding = 0) uniform ModelUniforms {
    mat4 model;
    vec4 color;             // Альбедо (RGB)
    vec4 specular_shininess;// Цвет блика (RGB) + Коэффициент блеска (W)
} object;

void main() {
    // Переводим локальную позицию вершины куба в мировое пространство
    vec4 world_pos = object.model * vec4(in_position, 1.0);
    out_world_pos = world_pos.xyz;

    // Передаем базовый цвет (цвет вершины * альбедо материала из ImGui)
    out_color = object.color.rgb;

    // Трансформируем вектор нормали в мировые координаты
    // Используем mat3(model), так как у нас равномерный масштаб.
    out_normal = normalize(mat3(object.model) * in_normal);

    // Финальная позиция для растеризатора Vulkan
    gl_Position = scene.view_projection * world_pos;
}
