/**
 * OpenGL context management for compute shader execution.
 */
module glcontext;

import bindbc.opengl;
import bindbc.glfw;
import std.stdio;
import std.string;

/**
 * RAII wrapper for OpenGL context.
 * Creates a headless context suitable for compute shaders.
 */
class GLContext
{
    private GLFWwindow* window;
    private bool initialized = false;
    
    this()
    {
        // Load GLFW
        GLFWSupport glfwRet = loadGLFW();
        if (glfwRet != glfwSupport)
        {
            throw new Exception("Failed to load GLFW library");
        }
        
        // Initialize GLFW
        if (!glfwInit())
        {
            throw new Exception("Failed to initialize GLFW");
        }
        
        // Request OpenGL 4.3 Core Profile (minimum for compute shaders)
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
        
        // Create invisible window (we only need the context)
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        window = glfwCreateWindow(1, 1, "TinyGrad-D Compute Context", null, null);
        
        if (!window)
        {
            glfwTerminate();
            throw new Exception("Failed to create GLFW window");
        }
        
        // Make context current
        glfwMakeContextCurrent(window);
        
        // Load OpenGL functions
        GLSupport glRet = loadOpenGL();
        if (glRet < GLSupport.gl43)
        {
            glfwDestroyWindow(window);
            glfwTerminate();
            throw new Exception("OpenGL 4.3 or higher required for compute shaders");
        }
        
        // Print GL info
        writeln("OpenGL Context Created:");
        writeln("  Vendor: ", fromStringz(glGetString(GL_VENDOR)));
        writeln("  Renderer: ", fromStringz(glGetString(GL_RENDERER)));
        writeln("  Version: ", fromStringz(glGetString(GL_VERSION)));
        writeln("  GLSL Version: ", fromStringz(glGetString(GL_SHADING_LANGUAGE_VERSION)));
        
        initialized = true;
    }
    
    ~this()
    {
        if (initialized)
        {
            if (window)
            {
                glfwDestroyWindow(window);
            }
            glfwTerminate();
        }
    }
    
    /**
     * Check for OpenGL errors and throw if any found.
     */
    void checkError(string location = __FILE__, int line = __LINE__)
    {
        GLenum err;
        while ((err = glGetError()) != GL_NO_ERROR)
        {
            string errorStr;
            switch (err)
            {
                case GL_INVALID_ENUM: errorStr = "GL_INVALID_ENUM"; break;
                case GL_INVALID_VALUE: errorStr = "GL_INVALID_VALUE"; break;
                case GL_INVALID_OPERATION: errorStr = "GL_INVALID_OPERATION"; break;
                case GL_OUT_OF_MEMORY: errorStr = "GL_OUT_OF_MEMORY"; break;
                case GL_INVALID_FRAMEBUFFER_OPERATION: errorStr = "GL_INVALID_FRAMEBUFFER_OPERATION"; break;
                default: errorStr = "UNKNOWN_ERROR"; break;
            }
            
            import std.format : format;
            throw new Exception(format!"OpenGL Error at %s:%d: %s (0x%04X)"(location, line, errorStr, err));
        }
    }
}

@("GLContext creation")
unittest
{
    // This test requires a display/GPU - skip in headless environments
    try
    {
        auto ctx = new GLContext();
        writeln("GLContext test: Successfully created OpenGL 4.3+ context");
    }
    catch (Exception e)
    {
        writeln("GLContext test: Skipped (no GPU/display available): ", e.msg);
    }
}
