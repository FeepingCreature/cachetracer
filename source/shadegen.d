/**
 * Shader code generation for element-wise operations.
 * Generates specialized GLSL compute shaders based on stride patterns.
 */
module shadegen;

import std.format;
import std.conv : to;
version(unittest) import dshould;

/**
 * Generate GLSL code to convert linear index to multi-dimensional indices.
 * 
 * For a tensor with dims [D0, D1, D2], this generates:
 *   uint idx0 = linear_idx / (D1 * D2);
 *   uint idx1 = (linear_idx / D2) % D1;
 *   uint idx2 = linear_idx % D2;
 * 
 * Params:
 *   rank = Number of dimensions
 *   varName = Name of linear index variable (e.g., "linear_idx")
 * 
 * Returns: GLSL code string
 */
string generateIndexDecomposition(size_t rank, string varName = "linear_idx")
{
    if (rank == 0)
        return "";
    
    if (rank == 1)
        return format!"    uint idx0 = %s;\n"(varName);
    
    string code = "";
    
    foreach (dim; 0 .. rank)
    {
        string indexName = format!"idx%d"(dim);
        
        if (dim == 0)
        {
            // First dimension: divide by product of all remaining dimensions
            // idx0 = linear_idx / (dim1 * dim2 * ... * dimN-1)
            code ~= format!"    uint %s = %s / dim_product_%d;\n"(indexName, varName, dim);
        }
        else if (dim == rank - 1)
        {
            // Last dimension: just modulo by last dimension size
            // idxN-1 = linear_idx % dimN-1
            code ~= format!"    uint %s = %s %% dim%d;\n"(indexName, varName, dim);
        }
        else
        {
            // Middle dimensions: divide by product of remaining, then modulo
            // idxK = (linear_idx / (dimK+1 * ... * dimN-1)) % dimK
            code ~= format!"    uint %s = (%s / dim_product_%d) %% dim%d;\n"(
                indexName, varName, dim, dim);
        }
    }
    
    return code;
}

/**
 * Generate GLSL code to calculate dimension products needed for index decomposition.
 * 
 * For dims [D0, D1, D2], generates:
 *   uniform uint dim0, dim1, dim2;
 *   const uint dim_product_0 = dim1 * dim2;  // Product of dims after 0
 *   const uint dim_product_1 = dim2;         // Product of dims after 1
 * 
 * Params:
 *   rank = Number of dimensions
 * 
 * Returns: GLSL code string
 */
string generateDimensionProducts(size_t rank)
{
    if (rank <= 1)
        return "";
    
    string code = "";
    
    // Generate dimension uniforms
    code ~= "    // Dimension sizes\n";
    foreach (dim; 0 .. rank)
        code ~= format!"    uniform uint dim%d;\n"(dim);
    
    code ~= "\n    // Dimension products for index calculation\n";
    
    // Generate products for each dimension (except last)
    foreach (dim; 0 .. rank - 1)
    {
        code ~= format!"    const uint dim_product_%d = "(dim);
        
        // Product of all dimensions after this one
        bool first = true;
        foreach (d; dim + 1 .. rank)
        {
            if (!first) code ~= " * ";
            code ~= format!"dim%d"(d);
            first = false;
        }
        
        code ~= ";\n";
    }
    
    return code;
}

/**
 * Generate GLSL code to calculate strided buffer index from multi-dimensional indices.
 * 
 * For strides [S0, S1, S2], generates:
 *   uint out_idx = out_offset + idx0 * S0 + idx1 * S1 + idx2 * S2;
 * 
 * Params:
 *   rank = Number of dimensions
 *   strides = Stride values for each dimension
 *   bufferName = Name prefix for the buffer (e.g., "out", "in_a")
 * 
 * Returns: GLSL code string
 */
string generateStridedIndex(size_t rank, const size_t[] strides, string bufferName)
{
    assert(strides.length == rank, "Strides length must match rank");
    
    if (rank == 0)
        return format!"    uint %s_idx = %s_offset;\n"(bufferName, bufferName);
    
    string code = format!"    uint %s_idx = %s_offset"(bufferName, bufferName);
    
    foreach (dim; 0 .. rank)
    {
        code ~= format!" + idx%d * %d"(dim, strides[dim]);
    }
    
    code ~= ";\n";
    
    return code;
}

/**
 * Generate complete element-wise operation shader.
 * 
 * Params:
 *   operation = GLSL expression for the operation (e.g., "in_a.data[in_a_idx] + in_b.data[in_b_idx]")
 *   rank = Number of dimensions
 *   outputStrides = Stride pattern for output tensor
 *   inputStrides = Array of stride patterns for input tensors
 * 
 * Returns: Complete GLSL shader source code
 */
string generateElementwiseShader(
    string operation,
    size_t rank,
    const size_t[] outputStrides,
    const size_t[][] inputStrides)
{
    assert(outputStrides.length == rank, "Output strides must match rank");
    foreach (i, strides; inputStrides)
        assert(strides.length == rank, format!"Input %d strides must match rank"(i));
    
    // Generate buffer declarations
    string bufferDecls = "layout(std430, binding = 0) buffer Output { float data[]; } out_buf;\n";
    foreach (i; 0 .. inputStrides.length)
    {
        char upperLetter = cast(char)('A' + i);  // Uppercase for buffer name (InputA, InputB, etc.)
        char lowerLetter = cast(char)('a' + i);  // Lowercase for variable name (in_a, in_b, etc.)
        bufferDecls ~= format!"    layout(std430, binding = %d) buffer Input%c { float data[]; } in_%c;\n"(
            i + 1, upperLetter, lowerLetter);
    }
    
    // Generate uniform declarations
    string uniforms = "uniform uint size;\n";
    uniforms ~= "    uniform uint out_offset";
    foreach (i; 0 .. inputStrides.length)
    {
        char letter = cast(char)('a' + i);
        uniforms ~= format!", in_%c_offset"(letter);
    }
    uniforms ~= ";\n";
    
    // Generate dimension products (if needed)
    string dimProducts = generateDimensionProducts(rank);
    
    // Generate index decomposition
    string indexDecomp = generateIndexDecomposition(rank);
    
    // Generate strided index calculations
    string indexCalcs = generateStridedIndex(rank, outputStrides, "out");
    foreach (i, strides; inputStrides)
    {
        char letter = cast(char)('a' + i);
        indexCalcs ~= generateStridedIndex(rank, strides, format!"in_%c"(letter));
    }
    
    // Assemble complete shader
    return format!q{#version 430
layout(local_size_x = 256) in;

%s
%s
void main() {
    uint linear_idx = gl_GlobalInvocationID.x;
    if (linear_idx >= size) return;

%s
%s
%s
    out_buf.data[out_idx] = %s;
}}(bufferDecls, uniforms, dimProducts, indexDecomp, indexCalcs, operation);
}

// Unit tests

@("generateIndexDecomposition - 1D")
unittest
{
    auto code = generateIndexDecomposition(1);
    assert(code == "    uint idx0 = linear_idx;\n");
}

@("generateIndexDecomposition - 2D")
unittest
{
    auto code = generateIndexDecomposition(2);
    code.dedent.should.be(`
        uint idx0 = linear_idx / dim_product_0;
        uint idx1 = linear_idx % dim1;
    `.dedent);
}

@("generateIndexDecomposition - 3D")
unittest
{
    auto code = generateIndexDecomposition(3);
    code.dedent.should.be(`
        uint idx0 = linear_idx / dim_product_0;
        uint idx1 = (linear_idx / dim_product_1) % dim1;
        uint idx2 = linear_idx % dim2;
    `.dedent);
}

@("generateDimensionProducts - 2D")
unittest
{
    auto code = generateDimensionProducts(2);
    code.dedent.should.be(`
        // Dimension sizes
        uniform uint dim0;
        uniform uint dim1;

        // Dimension products for index calculation
        const uint dim_product_0 = dim1;
    `.dedent);
}

@("generateDimensionProducts - 3D")
unittest
{
    auto code = generateDimensionProducts(3);
    code.dedent.should.be(`
        // Dimension sizes
        uniform uint dim0;
        uniform uint dim1;
        uniform uint dim2;

        // Dimension products for index calculation
        const uint dim_product_0 = dim1 * dim2;
        const uint dim_product_1 = dim2;
    `.dedent);
}

@("generateStridedIndex - contiguous 2D")
unittest
{
    auto code = generateStridedIndex(2, [3, 1], "out");
    assert(code == "    uint out_idx = out_offset + idx0 * 3 + idx1 * 1;\n");
}

@("generateStridedIndex - transposed 2D")
unittest
{
    auto code = generateStridedIndex(2, [1, 3], "in_a");
    assert(code == "    uint in_a_idx = in_a_offset + idx0 * 1 + idx1 * 3;\n");
}

@("generateStridedIndex - 3D")
unittest
{
    auto code = generateStridedIndex(3, [12, 4, 1], "out");
    assert(code == "    uint out_idx = out_offset + idx0 * 12 + idx1 * 4 + idx2 * 1;\n");
}

@("generateElementwiseShader - 2D add contiguous")
unittest
{
    auto shader = generateElementwiseShader(
        "in_a.data[in_a_idx] + in_b.data[in_b_idx]",
        2,
        [3, 1],
        [[3, 1], [3, 1]]);
    
    shader.should.equal(`
        #version 430
        layout(local_size_x = 256) in;

        layout(std430, binding = 0) buffer Output { float data[]; } out_buf;
            layout(std430, binding = 1) buffer InputA { float data[]; } in_a;
            layout(std430, binding = 2) buffer InputB { float data[]; } in_b;

        uniform uint size;
            uniform uint out_offset, in_a_offset, in_b_offset;

        void main() {
            uint linear_idx = gl_GlobalInvocationID.x;
            if (linear_idx >= size) return;

            // Dimension sizes
            uniform uint dim0;
            uniform uint dim1;

            // Dimension products for index calculation
            const uint dim_product_0 = dim1;

            uint idx0 = linear_idx / dim_product_0;
            uint idx1 = linear_idx % dim1;

            uint out_idx = out_offset + idx0 * 3 + idx1 * 1;
            uint in_a_idx = in_a_offset + idx0 * 3 + idx1 * 1;
            uint in_b_idx = in_b_offset + idx0 * 3 + idx1 * 1;

            out_buf.data[out_idx] = in_a.data[in_a_idx] + in_b.data[in_b_idx];
        }
    `.dedent);
}

@("generateElementwiseShader - 2D add transposed")
unittest
{
    auto shader = generateElementwiseShader(
        "in_a.data[in_a_idx] + in_b.data[in_b_idx]",
        2,
        [1, 3],
        [[1, 3], [3, 1]]);
    
    shader.should.equal(`
        #version 430
        layout(local_size_x = 256) in;

        layout(std430, binding = 0) buffer Output { float data[]; } out_buf;
            layout(std430, binding = 1) buffer InputA { float data[]; } in_a;
            layout(std430, binding = 2) buffer InputB { float data[]; } in_b;

        uniform uint size;
            uniform uint out_offset, in_a_offset, in_b_offset;

        void main() {
            uint linear_idx = gl_GlobalInvocationID.x;
            if (linear_idx >= size) return;

            // Dimension sizes
            uniform uint dim0;
            uniform uint dim1;

            // Dimension products for index calculation
            const uint dim_product_0 = dim1;

            uint idx0 = linear_idx / dim_product_0;
            uint idx1 = linear_idx % dim1;

            uint out_idx = out_offset + idx0 * 1 + idx1 * 3;
            uint in_a_idx = in_a_offset + idx0 * 1 + idx1 * 3;
            uint in_b_idx = in_b_offset + idx0 * 3 + idx1 * 1;

            out_buf.data[out_idx] = in_a.data[in_a_idx] + in_b.data[in_b_idx];
        }`
    .dedent);
}

@("generateElementwiseShader - 1D unary")
unittest
{
    auto shader = generateElementwiseShader(
        "-in_a.data[in_a_idx]",
        1,
        [1],
        [[1]]);
    
    shader.should.equal(`
        #version 430
        layout(local_size_x = 256) in;

        layout(std430, binding = 0) buffer Output { float data[]; } out_buf;
            layout(std430, binding = 1) buffer InputA { float data[]; } in_a;

        uniform uint size;
            uniform uint out_offset, in_a_offset;

        void main() {
            uint linear_idx = gl_GlobalInvocationID.x;
            if (linear_idx >= size) return;


            uint idx0 = linear_idx;

            uint out_idx = out_offset + idx0 * 1;
            uint in_a_idx = in_a_offset + idx0 * 1;

            out_buf.data[out_idx] = -in_a.data[in_a_idx];
        }`.dedent);
}

string dedent(string text)
{
    import std.algorithm : astrip = strip, count, filter, find, map, minElement, until;
    import std.range : drop;
    import std.string : chomp, empty, join, split, strip;

    const lines = text.chomp.split("\n");
    const prefixLength = lines
        .filter!(line => !line.strip.empty)
        .map!(line => line.until!(a => a != ' ').count)
        .minElement;
    return lines
        .astrip!(line => line.strip.empty)
        .map!(a => a.drop(prefixLength))
        .join("\n");
}
