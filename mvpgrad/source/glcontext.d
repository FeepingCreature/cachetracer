/**
 * OpenGL context management for compute shader execution.
 * Uses EGL for headless, thread-safe contexts.
 */
module glcontext;

import egl;  // ImportC EGL header
import gl;   // ImportC OpenGL header
import std.stdio;
import std.string;
import std.format;
import core.sync.mutex;

enum EGL_DEFAULT_DISPLAY = null;
enum EGL_NO_CONTEXT = null;
enum EGL_NO_SURFACE = null;

// Global EGL display - initialized once, shared by all contexts
private __gshared EGLDisplay globalDisplay;

shared static this()
{
    // Get default display
    globalDisplay = eglGetDisplay(cast(void*)EGL_DEFAULT_DISPLAY);
    if (globalDisplay is null)
    {
        throw new Exception("Failed to get EGL display");
    }

    // Initialize EGL
    EGLint major, minor;
    if (!eglInitialize(globalDisplay, &major, &minor))
    {
        throw new Exception("Failed to initialize EGL");
    }

    writeln("EGL initialized globally: ", major, ".", minor);
}

shared static ~this()
{
    if (globalDisplay !is null)
    {
        eglTerminate(globalDisplay);
        globalDisplay = null;
    }
}

/**
 * RAII wrapper for OpenGL context.
 * Creates a headless EGL context suitable for compute shaders.
 * Thread-safe - each thread can create its own context using the shared display.
 */
class GLContext
{
    private EGLContext context;
    private bool usingExternalContext;
    
    /**
     * Create a new EGL context, or use an existing GL context.
     * 
     * Params:
     *   useExisting = If true, assumes a valid GL context is already current
     *                 and skips EGL context creation. Useful when a window
     *                 library (GLFW, SDL) has already created a context.
     */
    this(bool useExisting = false)
    {
        if (useExisting)
        {
            // Use existing GL context - just verify it's valid
            usingExternalContext = true;
            context = null;
            
            // Verify we have a current context by checking GL version
            auto versionPtr = glGetString(GL_VERSION);
            if (versionPtr is null)
            {
                throw new Exception("No OpenGL context is current. Cannot use existing context.");
            }
            
            // Optional: verify compute shader support
            GLint major, minor;
            glGetIntegerv(GL_MAJOR_VERSION, &major);
            glGetIntegerv(GL_MINOR_VERSION, &minor);
            
            if (major < 4 || (major == 4 && minor < 3))
            {
                throw new Exception(format!"Existing OpenGL context version %d.%d is too old. Need 4.3+"(major, minor));
            }
            
            return;
        }
        
        // Create new EGL context (original behavior)
        usingExternalContext = false;
        // Serialize context creation to avoid driver race conditions
        synchronized
        {
            // Choose config for OpenGL (not ES)
            EGLint[3] configAttribs = [
                EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
                EGL_NONE
            ];
            
            EGLConfig config;
            EGLint numConfigs;
            if (!eglChooseConfig(globalDisplay, configAttribs.ptr, &config, 1, &numConfigs) || numConfigs == 0)
            {
                throw new Exception("Failed to choose EGL config");
            }
            
            // Bind OpenGL API (not ES)
            if (!eglBindAPI(EGL_OPENGL_API))
            {
                throw new Exception("Failed to bind OpenGL API");
            }
            
            // Create OpenGL 4.3 Core context
            EGLint[7] contextAttribs = [
                EGL_CONTEXT_MAJOR_VERSION, 4,
                EGL_CONTEXT_MINOR_VERSION, 3,
                EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
                EGL_NONE
            ];
            
            context = eglCreateContext(globalDisplay, config, EGL_NO_CONTEXT, contextAttribs.ptr);
            if (context is null)
            {
                throw new Exception("Failed to create EGL context (OpenGL 4.3 Core may not be supported)");
            }
            
            // Make context current (no surface needed for compute!)
            if (!eglMakeCurrent(globalDisplay, cast(void*)EGL_NO_SURFACE, cast(void*)EGL_NO_SURFACE, context))
            {
                eglDestroyContext(globalDisplay, context);
                throw new Exception("Failed to make EGL context current");
            }
        }
        
        // Verify OpenGL version (silent unless there's an issue)
        version(none) {
            auto versionStr = fromStringz(cast(const char*)glGetString(GL_VERSION));
            writeln("OpenGL Context Created:");
            writeln("  Vendor: ", fromStringz(cast(const char*)glGetString(GL_VENDOR)));
            writeln("  Renderer: ", fromStringz(cast(const char*)glGetString(GL_RENDERER)));
            writeln("  Version: ", versionStr);
            writeln("  GLSL Version: ", fromStringz(cast(const char*)glGetString(GL_SHADING_LANGUAGE_VERSION)));
        }
    }
    
    ~this()
    {
        if (!usingExternalContext && context !is null)
        {
            eglDestroyContext(globalDisplay, context);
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
    scope ctx = new GLContext();
    // Context created successfully - no output needed
}
