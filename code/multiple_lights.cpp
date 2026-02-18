#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>

#include <learnopengl/shader.h>
#include <learnopengl/camera.h>

// ---------------- Window ----------------
const unsigned int SCR_WIDTH  = 1280;
const unsigned int SCR_HEIGHT = 720;

// ---------------- Camera ----------------
Camera camera(glm::vec3(0.0f, 6.0f, 24.0f));
float lastX = SCR_WIDTH * 0.5f;
float lastY = SCR_HEIGHT * 0.5f;
bool firstMouse = true;

// ---------------- Timing ----------------
float deltaTime = 0.0f;
float lastFrame = 0.0f;

// ---------------- Scene parameters ----------------
bool  gAnimate = true;
float gSpeed   = 1.0f;

float gAmp     = 0.75f;   // radius wobble amplitude
float gTwist   = 0.55f;   // helix twist per disc
float gBaseR   = 5.0f;    // base radius (rod length)
int   gCount   = 22;      // number of discs

// mesh quality
int   gSeg     = 36;

// ---------------- Callbacks ----------------
void framebuffer_size_callback(GLFWwindow* window, int width, int height);
void mouse_callback(GLFWwindow* window, double xposIn, double yposIn);
void scroll_callback(GLFWwindow* window, double xoffset, double yoffset);
void processInput(GLFWwindow* window);

// ---------------- Mesh helpers ----------------
struct MeshGL {
    unsigned int VAO = 0;
    unsigned int VBO = 0;
    unsigned int EBO = 0;
    GLsizei indexCount = 0;
};

static glm::vec3 safeNormalize(const glm::vec3& v) {
    float len = glm::length(v);
    if (len < 1e-8f) return glm::vec3(0, 1, 0);
    return v / len;
}

// Build a closed cylinder with caps (Y axis). Interleaved: pos(3), normal(3)
static void buildCylinder(int seg, float radius, float height,
                          std::vector<float>& outV, std::vector<unsigned int>& outI)
{
    outV.clear();
    outI.clear();

    const float h = height * 0.5f;
    const float TWO_PI = 6.28318530718f;

    // side vertices (two rings)
    for (int i = 0; i <= seg; ++i) {
        float u = (float)i / (float)seg;
        float th = u * TWO_PI;
        float x = std::cos(th) * radius;
        float z = std::sin(th) * radius;
        glm::vec3 n = safeNormalize(glm::vec3(x, 0.0f, z));

        // top
        outV.insert(outV.end(), { x,  h, z,  n.x, n.y, n.z });
        // bottom
        outV.insert(outV.end(), { x, -h, z,  n.x, n.y, n.z });
    }

    // side indices
    int ringVerts = (seg + 1) * 2;
    for (int i = 0; i < seg; ++i) {
        unsigned int i0 = (unsigned int)(i * 2);
        unsigned int i1 = (unsigned int)(i * 2 + 1);
        unsigned int i2 = (unsigned int)((i + 1) * 2);
        unsigned int i3 = (unsigned int)((i + 1) * 2 + 1);

        outI.push_back(i0); outI.push_back(i1); outI.push_back(i2);
        outI.push_back(i2); outI.push_back(i1); outI.push_back(i3);
    }

    // cap vertices
    unsigned int baseIndex = (unsigned int)(outV.size() / 6);

    // top center
    outV.insert(outV.end(), { 0.0f, h, 0.0f,  0.0f, 1.0f, 0.0f });
    unsigned int topCenter = baseIndex++;
    // top ring
    for (int i = 0; i <= seg; ++i) {
        float u = (float)i / (float)seg;
        float th = u * TWO_PI;
        float x = std::cos(th) * radius;
        float z = std::sin(th) * radius;
        outV.insert(outV.end(), { x, h, z,  0.0f, 1.0f, 0.0f });
        baseIndex++;
    }
    // bottom center
    outV.insert(outV.end(), { 0.0f, -h, 0.0f,  0.0f, -1.0f, 0.0f });
    unsigned int botCenter = baseIndex++;
    // bottom ring
    for (int i = 0; i <= seg; ++i) {
        float u = (float)i / (float)seg;
        float th = u * TWO_PI;
        float x = std::cos(th) * radius;
        float z = std::sin(th) * radius;
        outV.insert(outV.end(), { x, -h, z,  0.0f, -1.0f, 0.0f });
        baseIndex++;
    }

    // top cap indices
    unsigned int topRingStart = topCenter + 1;
    for (int i = 0; i < seg; ++i) {
        outI.push_back(topCenter);
        outI.push_back(topRingStart + i);
        outI.push_back(topRingStart + i + 1);
    }

    // bottom cap indices (flip winding)
    unsigned int botRingStart = botCenter + 1;
    for (int i = 0; i < seg; ++i) {
        outI.push_back(botCenter);
        outI.push_back(botRingStart + i + 1);
        outI.push_back(botRingStart + i);
    }
}

static MeshGL uploadMesh(const std::vector<float>& v, const std::vector<unsigned int>& ind)
{
    MeshGL m{};
    glGenVertexArrays(1, &m.VAO);
    glGenBuffers(1, &m.VBO);
    glGenBuffers(1, &m.EBO);

    glBindVertexArray(m.VAO);

    glBindBuffer(GL_ARRAY_BUFFER, m.VBO);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(v.size() * sizeof(float)), v.data(), GL_STATIC_DRAW);

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, m.EBO);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)(ind.size() * sizeof(unsigned int)), ind.data(), GL_STATIC_DRAW);

    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(1);

    m.indexCount = (GLsizei)ind.size();
    return m;
}

static void destroyMesh(MeshGL& m)
{
    if (m.VAO) glDeleteVertexArrays(1, &m.VAO);
    if (m.VBO) glDeleteBuffers(1, &m.VBO);
    if (m.EBO) glDeleteBuffers(1, &m.EBO);
    m = {};
}

// ---------------- Reset ----------------
static void resetParams()
{
    gAnimate = true;
    gSpeed   = 1.0f;
    gAmp     = 0.75f;
    gTwist   = 0.55f;
    gBaseR   = 5.0f;
    gCount   = 22;
}

int main()
{
    glfwInit();
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    GLFWwindow* window = glfwCreateWindow(SCR_WIDTH, SCR_HEIGHT, "Kinetic Disc Sculpture (Multiple Lights)", nullptr, nullptr);
    if (!window) { std::cerr << "Failed to create GLFW window\n"; glfwTerminate(); return -1; }
    glfwMakeContextCurrent(window);

    glfwSetFramebufferSizeCallback(window, framebuffer_size_callback);
    glfwSetCursorPosCallback(window, mouse_callback);
    glfwSetScrollCallback(window, scroll_callback);
    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);

    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
        std::cerr << "Failed to initialize GLAD\n";
        return -1;
    }
    glEnable(GL_DEPTH_TEST);

    // Shaders (filenames as requested)
    Shader shader("6.multiple_lights.vs", "6.multiple_lights.fs");

    // ---------- Build procedural meshes ----------
    std::vector<float> v; std::vector<unsigned int> ind;

    // Pole (thin cylinder)
    buildCylinder(gSeg, 0.12f, 18.0f, v, ind);
    MeshGL poleMesh = uploadMesh(v, ind);

    // Disc (coin) -> short cylinder scaled into ellipse later
    buildCylinder(gSeg, 1.0f, 0.18f, v, ind);
    MeshGL discMesh = uploadMesh(v, ind);

    // ---------- Render loop ----------
    while (!glfwWindowShouldClose(window))
    {
        float currentFrame = (float)glfwGetTime();
        deltaTime = currentFrame - lastFrame;
        lastFrame = currentFrame;

        processInput(window);

        glClearColor(0.97f, 0.97f, 0.98f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        float t = gAnimate ? currentFrame * gSpeed : 0.0f;

        shader.use();

        glm::mat4 projection = glm::perspective(glm::radians(camera.Zoom),
            (float)SCR_WIDTH / (float)SCR_HEIGHT, 0.1f, 200.0f);
        glm::mat4 view = camera.GetViewMatrix();
        shader.setMat4("projection", projection);
        shader.setMat4("view", view);

        // material
        shader.setFloat("shininess", 64.0f);
        shader.setVec3("viewPos", camera.Position);

        // ---------- Multiple lights ----------
        // Dir light (soft white)
        shader.setVec3("dirLight.direction", glm::normalize(glm::vec3(-0.25f, -1.0f, -0.2f)));
        shader.setVec3("dirLight.color", glm::vec3(1.0f));

        // Point light 0 (purple)
        shader.setVec3("pointLights[0].position", glm::vec3(6.0f, 10.0f, 6.0f));
        shader.setVec3("pointLights[0].color", glm::vec3(0.65f, 0.25f, 1.0f));
        shader.setFloat("pointLights[0].constant", 1.0f);
        shader.setFloat("pointLights[0].linear", 0.045f);
        shader.setFloat("pointLights[0].quadratic", 0.0075f);

        // Point light 1 (blue)
        shader.setVec3("pointLights[1].position", glm::vec3(-6.0f, 7.0f, 8.0f));
        shader.setVec3("pointLights[1].color", glm::vec3(0.25f, 0.55f, 1.0f));
        shader.setFloat("pointLights[1].constant", 1.0f);
        shader.setFloat("pointLights[1].linear", 0.045f);
        shader.setFloat("pointLights[1].quadratic", 0.0075f);

        // Spotlight from camera (white)
        shader.setVec3("spotLight.position", camera.Position);
        shader.setVec3("spotLight.direction", camera.Front);
        shader.setVec3("spotLight.color", glm::vec3(1.0f));
        shader.setFloat("spotLight.cutOff", glm::cos(glm::radians(12.5f)));
        shader.setFloat("spotLight.outerCutOff", glm::cos(glm::radians(17.5f)));
        shader.setFloat("spotLight.constant", 1.0f);
        shader.setFloat("spotLight.linear", 0.04f);
        shader.setFloat("spotLight.quadratic", 0.007f);

        // ---------- Draw pole ----------
        glBindVertexArray(poleMesh.VAO);
        {
            glm::mat4 model(1.0f);
            model = glm::translate(model, glm::vec3(0.0f, 9.0f, 0.0f));
            shader.setMat4("model", model);
            shader.setVec3("baseColor", glm::vec3(0.85f)); // metallic-ish light gray
            glDrawElements(GL_TRIANGLES, poleMesh.indexCount, GL_UNSIGNED_INT, 0);
        }

        // ---------- Draw discs + rods ----------
        // Layout: helix around the pole, each disc at end of a rod.
        for (int i = 0; i < gCount; ++i) {
            float p = (gCount <= 1) ? 0.0f : (float)i / (float)(gCount - 1);
            float y = 1.0f + p * 16.0f;

            // helix angle + slight wobble
            float angle = i * gTwist + 0.35f * std::sin(t * 0.9f + i * 0.6f);

            // rod length (radius) wobbles smoothly
            float r = gBaseR + gAmp * std::sin(t * 1.2f + i * 0.7f);

            // ---------- Disc ----------
            glBindVertexArray(discMesh.VAO);
            {
                glm::mat4 model(1.0f);
                model = glm::translate(model, glm::vec3(0.0f, y, 0.0f));
                model = glm::rotate(model, angle, glm::vec3(0, 1, 0));
                model = glm::translate(model, glm::vec3(r, 0.0f, 0.0f));

                // tilt disc a bit + animate tilt (amplitude affects)
                float tilt = glm::radians(20.0f) * std::sin(t * 1.1f + i * 0.4f);
                model = glm::rotate(model, tilt, glm::vec3(0, 0, 1));

                // make it "oval" like in the picture
                model = glm::scale(model, glm::vec3(1.25f, 0.18f, 0.95f));

                shader.setMat4("model", model);

                // alternate slightly different shades
                float shade = 0.80f + 0.15f * std::sin(i * 1.7f);
                shader.setVec3("baseColor", glm::vec3(shade));

                glDrawElements(GL_TRIANGLES, discMesh.indexCount, GL_UNSIGNED_INT, 0);
            }
        }

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    destroyMesh(poleMesh);
    destroyMesh(discMesh);

    glfwTerminate();
    return 0;
}

// ---------------- Input ----------------
void processInput(GLFWwindow* window)
{
    if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS)
        glfwSetWindowShouldClose(window, true);

    // camera
    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) camera.ProcessKeyboard(FORWARD, deltaTime);
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) camera.ProcessKeyboard(BACKWARD, deltaTime);
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) camera.ProcessKeyboard(LEFT, deltaTime);
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) camera.ProcessKeyboard(RIGHT, deltaTime);

    // SPACE toggle
    static bool spaceWasDown = false;
    bool spaceDown = glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS;
    if (spaceDown && !spaceWasDown) gAnimate = !gAnimate;
    spaceWasDown = spaceDown;

    // reset
    static bool rWasDown = false;
    bool rDown = glfwGetKey(window, GLFW_KEY_R) == GLFW_PRESS;
    if (rDown && !rWasDown) resetParams();
    rWasDown = rDown;

    // speed J/K
    if (glfwGetKey(window, GLFW_KEY_J) == GLFW_PRESS) gSpeed = std::max(0.1f, gSpeed - 0.9f * deltaTime);
    if (glfwGetKey(window, GLFW_KEY_K) == GLFW_PRESS) gSpeed = std::min(6.0f, gSpeed + 0.9f * deltaTime);

    // amplitude N/M
    if (glfwGetKey(window, GLFW_KEY_N) == GLFW_PRESS) gAmp = std::max(0.0f, gAmp - 0.9f * deltaTime);
    if (glfwGetKey(window, GLFW_KEY_M) == GLFW_PRESS) gAmp = std::min(4.0f, gAmp + 0.9f * deltaTime);

    // twist 3/4
    if (glfwGetKey(window, GLFW_KEY_3) == GLFW_PRESS) gTwist = std::max(0.0f, gTwist - 0.8f * deltaTime);
    if (glfwGetKey(window, GLFW_KEY_4) == GLFW_PRESS) gTwist = std::min(3.5f, gTwist + 0.8f * deltaTime);

    // radius 5/6
    if (glfwGetKey(window, GLFW_KEY_5) == GLFW_PRESS) gBaseR = std::max(1.5f, gBaseR - 1.2f * deltaTime);
    if (glfwGetKey(window, GLFW_KEY_6) == GLFW_PRESS) gBaseR = std::min(10.0f, gBaseR + 1.2f * deltaTime);

    // count 1/2 (step)
    static bool oneWasDown = false, twoWasDown = false;
    bool oneDown = glfwGetKey(window, GLFW_KEY_1) == GLFW_PRESS;
    bool twoDown = glfwGetKey(window, GLFW_KEY_2) == GLFW_PRESS;

    if (oneDown && !oneWasDown) gCount = std::max(6, gCount - 1);
    if (twoDown && !twoWasDown) gCount = std::min(60, gCount + 1);

    oneWasDown = oneDown;
    twoWasDown = twoDown;
}

// ---------------- Callbacks ----------------
void framebuffer_size_callback(GLFWwindow*, int width, int height)
{
    glViewport(0, 0, width, height);
}

void mouse_callback(GLFWwindow*, double xposIn, double yposIn)
{
    float xpos = (float)xposIn;
    float ypos = (float)yposIn;

    if (firstMouse) { lastX = xpos; lastY = ypos; firstMouse = false; }

    float xoffset = xpos - lastX;
    float yoffset = lastY - ypos;

    lastX = xpos;
    lastY = ypos;

    camera.ProcessMouseMovement(xoffset, yoffset);
}

void scroll_callback(GLFWwindow*, double, double yoffset)
{
    camera.ProcessMouseScroll((float)yoffset);
}
