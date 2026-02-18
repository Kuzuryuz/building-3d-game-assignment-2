#version 330 core
out vec4 FragColor;

in vec3 FragPos;
in vec3 Normal;

uniform vec3 viewPos;

// material
uniform vec3 baseColor;
uniform float shininess;

struct DirLight {
    vec3 direction;
    vec3 color;
};

struct PointLight {
    vec3 position;
    vec3 color;
    float constant;
    float linear;
    float quadratic;
};

struct SpotLight {
    vec3 position;
    vec3 direction;
    vec3 color;
    float cutOff;
    float outerCutOff;
    float constant;
    float linear;
    float quadratic;
};

uniform DirLight dirLight;
uniform PointLight pointLights[2];
uniform SpotLight spotLight;

vec3 CalcDirLight(DirLight light, vec3 normal, vec3 viewDir);
vec3 CalcPointLight(PointLight light, vec3 normal, vec3 fragPos, vec3 viewDir);
vec3 CalcSpotLight(SpotLight light, vec3 normal, vec3 fragPos, vec3 viewDir);

void main()
{
    vec3 norm = normalize(Normal);
    vec3 viewDir = normalize(viewPos - FragPos);

    vec3 result = vec3(0.0);

    result += CalcDirLight(dirLight, norm, viewDir);
    result += CalcPointLight(pointLights[0], norm, FragPos, viewDir);
    result += CalcPointLight(pointLights[1], norm, FragPos, viewDir);
    result += CalcSpotLight(spotLight, norm, FragPos, viewDir);

    FragColor = vec4(result, 1.0);
}

vec3 phong(vec3 lightColor, vec3 lightDir, vec3 normal, vec3 viewDir)
{
    float diff = max(dot(normal, lightDir), 0.0);

    vec3 reflectDir = reflect(-lightDir, normal);
    float spec = pow(max(dot(viewDir, reflectDir), 0.0), shininess);

    vec3 ambient  = 0.12 * baseColor * lightColor;
    vec3 diffuse  = 0.85 * diff * baseColor * lightColor;
    vec3 specular = 0.30 * spec * lightColor;

    return ambient + diffuse + specular;
}

vec3 CalcDirLight(DirLight light, vec3 normal, vec3 viewDir)
{
    vec3 lightDir = normalize(-light.direction);
    return phong(light.color, lightDir, normal, viewDir);
}

vec3 CalcPointLight(PointLight light, vec3 normal, vec3 fragPos, vec3 viewDir)
{
    vec3 lightDir = normalize(light.position - fragPos);
    vec3 col = phong(light.color, lightDir, normal, viewDir);

    float dist = length(light.position - fragPos);
    float att = 1.0 / (light.constant + light.linear * dist + light.quadratic * dist * dist);
    return col * att;
}

vec3 CalcSpotLight(SpotLight light, vec3 normal, vec3 fragPos, vec3 viewDir)
{
    vec3 lightDir = normalize(light.position - fragPos);

    float theta = dot(lightDir, normalize(-light.direction));
    float eps = (light.cutOff - light.outerCutOff);
    float intensity = clamp((theta - light.outerCutOff) / eps, 0.0, 1.0);

    vec3 col = phong(light.color, lightDir, normal, viewDir);

    float dist = length(light.position - fragPos);
    float att = 1.0 / (light.constant + light.linear * dist + light.quadratic * dist * dist);

    return col * att * intensity;
}
