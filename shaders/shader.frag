#version 450 core

layout(location = 0) in vec3 in_world_pos;
layout(location = 1) in vec3 in_color;
layout(location = 2) in vec3 in_normal;

layout(location = 0) out vec4 out_color;

layout(std140, set = 0, binding = 0) uniform SceneUniforms {
    mat4 view_projection;
    vec4 camera_position;
    vec4 ambient;
    vec4 light_direction;
    vec4 light_color_intensity;
    uvec4 light_counts;
} scene;

layout(std140, set = 1, binding = 0) uniform ModelUniforms {
    mat4 model;
    vec4 color;
    vec4 specular_shininess;
} object;
// ========================================================================
// ДОБАВИТЬ: СТРУКТУРЫ И STORAGE-БУФЕРЫ ДЛЯ ЛАМП И ПРОЖЕКТОРОВ
// ========================================================================
struct PointLight {
    vec4 position; // XYZ — позиция в мире; W — не используется
    vec4 color;    // RGB — цвет лампочки; W — интенсивность
    vec4 atten;    // X — constant, Y — linear, Z — quadratic; W — не используется
};

struct SpotLight {
    vec4 position;  // XYZ — позиция в мире; W — не используется
    vec4 direction; // XYZ — направление луча; W — не используется
    vec4 color;     // RGB — цвет; W — интенсивность
    vec4 atten;     // X — constant, Y — linear, Z — quadratic; W — не используется
    vec4 angles;    // X — cos(внутреннего угла), Y — cos(внешнего угла); ZW — не используются
};

layout(std430, set = 0, binding = 1) readonly buffer PointLightBuffer {
    PointLight lights[];
} point_light_buffer;

layout(std430, set = 0, binding = 2) readonly buffer SpotLightBuffer {
    SpotLight lights[];
} spot_light_buffer;

void main() {
    // Нормализуем входные векторы 
    vec3 N = normalize(in_normal);
    vec3 V = normalize(scene.camera_position.xyz - in_world_pos);
    
    // Инвертируем вектор направления, чтобы получить вектор к солнцу
    vec3 L_sun = normalize(-scene.light_direction.xyz);

    vec3 ambient_part = scene.ambient.rgb * in_color;

    // Инициализируем диффузную и зеркальную составляющие от направленного света (Солнца)
    float diff_sun = max(dot(N, L_sun), 0.0);
    vec3 sun_color = scene.light_color_intensity.rgb * scene.light_color_intensity.w;
    vec3 total_diffuse = diff_sun * in_color * sun_color;
    vec3 total_specular = vec3(0.0);

    float shininess = object.specular_shininess.w;

    if (diff_sun > 0.0) {
        vec3 H_sun = normalize(L_sun + V);
        total_specular += pow(max(dot(N, H_sun), 0.0), shininess) * object.specular_shininess.rgb * sun_color;
    }

    // Извлекаем количество активных источников
    uint point_count = scene.light_counts.x;
    uint spot_count  = scene.light_counts.y;

    // ЦИКЛ РАСЧЕТА ТОЧЕЧНЫХ ИСТОЧНИКОВ (POINT LIGHTS)
    for (uint i = 0; i < point_count; ++i) {
        PointLight light = point_light_buffer.lights[i];
        
        // Вектор от пикселя к лампочке и расстояние
        vec3 light_vec = light.position.xyz - in_world_pos;
        float dist = length(light_vec);
        vec3 L = normalize(light_vec);

        // Расчет затухания 
        float attenuation = 1.0 / (light.atten.x + light.atten.y * dist + light.atten.z * dist * dist);
        vec3 cur_light_color = light.color.rgb * light.color.w * attenuation;

        // Diffuse компонент
        float diff_factor = max(dot(N, L), 0.0);
        total_diffuse += diff_factor * in_color * cur_light_color;

        // Specular компонент
        if (diff_factor > 0.0) {
            vec3 H = normalize(L + V);
            total_specular += pow(max(dot(N, H), 0.0), shininess) * object.specular_shininess.rgb * cur_light_color;
        }
    }

    // ЦИКЛ РАСЧЕТА ПРОЖЕКТОРОВ (SPOT LIGHTS) С МЯГКИМИ КРАЯМИ
    for (uint i = 0; i < spot_count; ++i) {
        SpotLight spot = spot_light_buffer.lights[i];

        vec3 light_vec = spot.position.xyz - in_world_pos;
        float dist = length(light_vec);
        vec3 L = normalize(light_vec);

        // Направление прожектора должно смотреть ОТ источника, нормализуем его
        vec3 spot_dir = normalize(spot.direction.xyz);

        // Косинус угла между лучом к пикселю и осью прожектора (-L, так как spot_dir и L направлены навстречу)
        float current_cos = dot(-L, spot_dir);

        // Проверяем, попадает ли пиксель в конус освещения
        // (в косинусах: чем меньше угол, тем больше косинус, поэтому проверяем > outer_cos)
        if (current_cos > spot.angles.y) {
            // Расчет базового затухания по расстоянию
            float attenuation = 1.0 / (spot.atten.x + spot.atten.y * dist + spot.atten.z * dist * dist);
            
            // Расчет мягких краев (интерполяция интенсивности между внутренним и внешним конусами)
            float inner_cos = spot.angles.x;
            float outer_cos = spot.angles.y;
            float intensity = clamp((current_cos - outer_cos) / (inner_cos - outer_cos), 0.0, 1.0);

            vec3 cur_spot_color = spot.color.rgb * spot.color.w * attenuation * intensity;

            // Diffuse компонент
            float diff_factor = max(dot(N, L), 0.0);
            total_diffuse += diff_factor * in_color * cur_spot_color;

            // Specular компонент
            if (diff_factor > 0.0) {
                vec3 H = normalize(L + V);
                total_specular += pow(max(dot(N, H), 0.0), shininess) * object.specular_shininess.rgb * cur_spot_color;
            }
        }
    }

    // Сборка итогового цвета из накопленных компонентов
    vec3 result_color = ambient_part + total_diffuse + total_specular;

    // Простая гамма-коррекция для естественного отображения цветов на мониторе
    result_color = pow(result_color, vec3(1.0 / 2.2));

    out_color = vec4(result_color, 1.0);
}
