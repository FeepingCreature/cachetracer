/**
 * OpenGL compute shader compilation and execution.
 */
module glshader;

import gl;  // ImportC OpenGL header
import glcontext;
import std.stdio;
import std.string;
import std.conv;

/**
 * Compiled compute shader program.
 */
class ComputeShader
{
    private GLuint program;
    private GLContext context;
    
    this(GLContext context, string source)
    {
        this.context = context;
        
        // Create shader
        GLuint shader = glCreateShader(GL_COMPUTE_SHADER);
        context.checkError();
        
        // Compile shader
        auto sourcePtr = source.toStringz();
        auto sourceLen = cast(int)source.length;
        glShaderSource(shader, 1, &sourcePtr, &sourceLen);
        glCompileShader(shader);
        
        // Check compilation status
        GLint success;
        glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
        if (!success)
        {
            char[512] infoLog;
            glGetShaderInfoLog(shader, 512, null, infoLog.ptr);
            glDeleteShader(shader);
            throw new Exception("Compute shader compilation failed:\n" ~ 
                               fromStringz(infoLog.ptr).idup ~ 
                               "\n\nShader source:\n" ~ source);
        }
        
        // Create program
        program = glCreateProgram();
        if (program == 0)
        {
            glDeleteShader(shader);
            throw new Exception("Failed to create shader program");
        }
        
        glAttachShader(program, shader);
        glLinkProgram(program);
        
        // Check linking status
        glGetProgramiv(program, GL_LINK_STATUS, &success);
        if (!success)
        {
            char[512] infoLog;
            glGetProgramInfoLog(program, 512, null, infoLog.ptr);
            glDeleteProgram(program);
            glDeleteShader(shader);
            throw new Exception("Shader program linking failed:\n" ~ 
                               fromStringz(infoLog.ptr).idup ~ 
                               "\n\nShader source:\n" ~ source);
        }
        
        // Clean up shader (no longer needed after linking)
        glDeleteShader(shader);
        context.checkError();
    }
    
    ~this()
    {
        if (program)
        {
            glDeleteProgram(program);
        }
    }
    
    /**
     * Bind this shader for use.
     */
    void use()
    {
        if (program == 0)
        {
            throw new Exception("Cannot use invalid shader program (program == 0)");
        }
        glUseProgram(program);
        context.checkError();
    }
    
    /**
     * Set a uniform integer.
     * Asserts if uniform not found - this indicates a bug in shader generation.
     */
    void setUniform(string name, int value)
    {
        GLint location = glGetUniformLocation(program, name.toStringz());
        assert(location != -1, "Uniform '" ~ name ~ "' not found in shader");
        glUniform1i(location, value);
        context.checkError();
    }
    
    /**
     * Set a uniform unsigned integer.
     * Asserts if uniform not found - this indicates a bug in shader generation.
     */
    void setUniform(string name, uint value)
    {
        GLint location = glGetUniformLocation(program, name.toStringz());
        assert(location != -1, "Uniform '" ~ name ~ "' not found in shader");
        glUniform1ui(location, value);
        context.checkError();
    }
    
    /**
     * Set a uniform float.
     * Asserts if uniform not found - this indicates a bug in shader generation.
     */
    void setUniform(string name, float value)
    {
        GLint location = glGetUniformLocation(program, name.toStringz());
        assert(location != -1, "Uniform '" ~ name ~ "' not found in shader");
        glUniform1f(location, value);
        context.checkError();
    }
    
    /**
     * Bind a shader storage buffer object to a binding point.
     */
    void bindSSBO(uint binding, GLuint buffer)
    {
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, binding, buffer);
        context.checkError();
    }
    
    /**
     * Dispatch compute shader.
     * 
     * Params:
     *   numWorkGroups = Number of work groups in each dimension (x, y, z)
     */
    void dispatch(uint x, uint y = 1, uint z = 1)
    {
        glDispatchCompute(x, y, z);
        context.checkError();
        
        // Memory barrier to ensure writes are visible
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        context.checkError();
    }
}

@("ComputeShader basic test")
unittest
{
    scope ctx = new GLContext();
    
    // Simple compute shader that does nothing
    string source = q{
        #version 430
        layout(local_size_x = 1) in;
        void main() {
            // Do nothing
        }
    };
    
    scope shader = new ComputeShader(ctx, source);
    shader.use();
    shader.dispatch(1);
    
    // Shader compiled and dispatched successfully - no output needed
}
