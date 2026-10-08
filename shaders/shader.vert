#version 450 core

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_color;

layout(location = 0) out vec3 out_color;

layout(std140, set = 0, binding = 0) uniform GlobalUniforms {
    float angleX;
    float angleY;
    float aspect;
    int isPerspective; 
    float posX;
    float posY;
    float scaleX;
    float scaleY;
    vec3 baseColor; // Получаем цвет из палитры ImGui
} ubo;

void main() {
    // Масштабирование
    float x = in_position.x * ubo.scaleX;
    float y = in_position.y * ubo.scaleY;
    float z = in_position.z;

    // Повороты
    float x1 = x * cos(ubo.angleY) - z * sin(ubo.angleY);
    float z1 = x * sin(ubo.angleY) + z * cos(ubo.angleY);

    float y2 = y * cos(ubo.angleX) - z1 * sin(ubo.angleX);
    float z2 = y * sin(ubo.angleX) + z1 * cos(ubo.angleX);

    // Перемещение по орбите
    x1 += ubo.posX;
    y2 += ubo.posY;

    // Переключение проекций
    float projected_x = 0.0;
    float projected_y = 0.0;
    float depth_for_vulkan = 0.0;

    if (ubo.isPerspective == 1) {
        float distance = 2.0;
        float z_final = z2 + distance; // Отодвигаем куб, чтобы z_final не был равен 0
        
        projected_x = (x1 / z_final) / ubo.aspect; // Перспектива: делим на глубину Z
        projected_y = y2 / z_final;
        depth_for_vulkan = z_final / 10.0;
    } else {
        projected_x = x1 / ubo.aspect; // Ортография: деления на глубину Z НЕТ!
        projected_y = y2;
        depth_for_vulkan = (z2 + 2.0) / 10.0;
    }

    gl_Position = vec4(projected_x * 1.5, projected_y * 1.5, depth_for_vulkan, 1.0);
    
    // Умножаем цвет вершины на цвет из палитры ImGui
    out_color = in_color * ubo.baseColor;
}
