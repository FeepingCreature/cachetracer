/**
 * Shader code generation for element-wise operations.
 * Generates specialized GLSL compute shaders based on stride patterns.
 */
module shadegen;

import shadertemplate : Callbacks, dedent, loop, merge, processTemplate, val, when;
import std.algorithm;
import std.array : appender, array;
import std.format;
import std.conv : to;
import std.string : strip;
import std.utf : toUTF8;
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
string delegate(string content, Callbacks callbacks) generateIndexDecomposition(
    size_t rank, string varName = "linear_idx")
{
    if (rank == 0)
        return (string content, Callbacks callbacks) => content;

    if (rank == 1) return (string content, Callbacks callbacks) {
        return format!"uint idx0 = %s;"(varName).indentLineLike(content);
    };

    return (string content, Callbacks callbacks) {
        string code = "";

        foreach (dim; 0 .. rank)
        {
            string indexName = format!"idx%d"(dim);

            if (dim == 0)
            {
                // First dimension: divide by product of all remaining dimensions
                // idx0 = linear_idx / (dim1 * dim2 * ... * dimN-1)
                code ~= format!"uint %s = %s / dim_product_%d;"(indexName, varName, dim).indentLineLike(content);
            }
            else if (dim == rank - 1)
            {
                // Last dimension: just modulo by last dimension size
                // idxN-1 = linear_idx % dimN-1
                code ~= format!"uint %s = %s %% dim%d;"(indexName, varName, dim).indentLineLike(content);
            }
            else
            {
                // Middle dimensions: divide by product of remaining, then modulo
                // idxK = (linear_idx / (dimK+1 * ... * dimN-1)) % dimK
                code ~= format!"uint %s = (%s / dim_product_%d) %% dim%d;"(
                    indexName, varName, dim, dim).indentLineLike(content);
            }
        }
        return code;
    };
}

string indentLineLike(string line, string content)
{
    const prefix = content.until("\n").array.toUTF8;
    const suffix = content.find("\n");

    return prefix ~ line ~ suffix;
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
        return format!"uint %s_idx = %s_offset;"(bufferName, bufferName);
    
    string code = format!"uint %s_idx = %s_offset"(bufferName, bufferName);
    
    foreach (dim; 0 .. rank)
    {
        code ~= format!" + idx%d * %d"(dim, strides[dim]);
    }
    code ~= ";";
    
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
    
    const size_t numInputs = inputStrides.length;
    const bool needsDimProducts = rank > 1;
    
    // Loop over input buffers
    auto forInputBuffers = (string content, Callbacks cbs) {
        auto result = appender!string;
        foreach (i; 0 .. numInputs)
        {
            result ~= processTemplate(content, cbs.merge([
                "i": val(i),
                "binding": val(i + 1),
                "upper": val(cast(char)('A' + i)),
                "lower": val(cast(char)('a' + i)),
            ]));
        }
        return result.data;
    };
    
    // Loop for offset uniforms
    auto forOffsets = (string content, Callbacks cbs) {
        auto result = appender!string;
        foreach (i; 0 .. numInputs)
        {
            result ~= processTemplate(content, cbs.merge([
                "lower": val(cast(char)('a' + i)),
            ]));
        }
        return result.data;
    };
    
    // Loop for strided index calculations (output + all inputs)
    auto forStridedIndices = (string content, Callbacks cbs) {
        auto result = appender!string;

        // Output index
        result ~= generateStridedIndex(rank, outputStrides, "out").indentLineLike(content);
        // Input indices
        foreach (i, strides; inputStrides)
        {
            char letter = cast(char)('a' + i);
            result ~= generateStridedIndex(rank, strides, format!"in_%c"(letter)).indentLineLike(content);
        }
        return result.data;
    };

    auto forDimProducts = (string content, Callbacks cbs) {
        auto result = appender!string;
        foreach (d; 0 .. rank - 1)
        {
            // Build product string: dim1 * dim2 * ...
            string product = "";
            bool first = true;
            foreach (dd; d + 1 .. rank)
            {
                if (!first) product ~= " * ";
                product ~= format!"dim%d"(dd);
                first = false;
            }
            result ~= processTemplate(content, cbs.merge([
                "d": val(d),
                "product": val(product),
            ]));
        }
        return result.data;
    };
    
    return q{
        #version 430
        layout(local_size_x = 256) in;

        layout(std430, binding = 0) buffer Output { float data[]; } out_buf;
        %{for_input_buffers layout(std430, binding = %{binding%}) buffer Input%{upper%} { float data[]; } in_%{lower%};%}

        uniform uint size;
        uniform uint out_offset%{for_offsets , in_%{lower%}_offset%};
        %{if_dims_needed // Dimension sizes
        %{for_dims_1 uniform uint dim%{d%};%}

        // Dimension products for index calculation
        %{for_dim_products uint dim_product_%{d%} = %{product%};%}%}

        void main() {
            uint linear_idx = gl_GlobalInvocationID.x;
            if (linear_idx >= size) return;

            %{index_decomp%}

            %{strided_indices%}

            out_buf.data[out_idx] = %{operation%};
        }
    }.processTemplate([
        "for_input_buffers": forInputBuffers,
        "for_offsets": forOffsets,
        "if_dims_needed": when(needsDimProducts),
        "for_dims_1": loop("d", 1, rank),
        "for_dim_products": forDimProducts,
        "index_decomp": generateIndexDecomposition(rank),
        "strided_indices": forStridedIndices,
        "operation": val(operation),
    ]).dedent;
}

// Unit tests

@("generateIndexDecomposition - 1D")
unittest
{
    auto code = generateIndexDecomposition(1)("    \n", Callbacks(null));
    assert(code == "    uint idx0 = linear_idx;\n");
}

@("generateIndexDecomposition - 2D")
unittest
{
    auto code = generateIndexDecomposition(2)("\n", Callbacks(null));
    code.strip.should.be(`
        uint idx0 = linear_idx / dim_product_0;
        uint idx1 = linear_idx % dim1;
    `.dedent);
}

@("generateIndexDecomposition - 3D")
unittest
{
    auto code = generateIndexDecomposition(3)("\n", Callbacks(null));
    code.strip.should.be(`
        uint idx0 = linear_idx / dim_product_0;
        uint idx1 = (linear_idx / dim_product_1) % dim1;
        uint idx2 = linear_idx % dim2;
    `.dedent);
}


@("generateStridedIndex - contiguous 2D")
unittest
{
    auto code = generateStridedIndex(2, [3, 1], "out");
    assert(code == "uint out_idx = out_offset + idx0 * 3 + idx1 * 1;");
}

@("generateStridedIndex - transposed 2D")
unittest
{
    auto code = generateStridedIndex(2, [1, 3], "in_a");
    assert(code == "uint in_a_idx = in_a_offset + idx0 * 1 + idx1 * 3;");
}

@("generateStridedIndex - 3D")
unittest
{
    auto code = generateStridedIndex(3, [12, 4, 1], "out");
    code.should.be("uint out_idx = out_offset + idx0 * 12 + idx1 * 4 + idx2 * 1;");
}

@("generateElementwiseShader - 2D add contiguous")
unittest
{
    auto shader = generateElementwiseShader(
        "in_a.data[in_a_idx] + in_b.data[in_b_idx]",
        2,
        [3, 1],
        [[3, 1], [3, 1]]);
    
    shader.should.equal(q{
        #version 430
        layout(local_size_x = 256) in;

        layout(std430, binding = 0) buffer Output { float data[]; } out_buf;
        layout(std430, binding = 1) buffer InputA { float data[]; } in_a;
        layout(std430, binding = 2) buffer InputB { float data[]; } in_b;

        uniform uint size;
        uniform uint out_offset, in_a_offset, in_b_offset;
        // Dimension sizes
        uniform uint dim1;

        // Dimension products for index calculation
        uint dim_product_0 = dim1;

        void main() {
            uint linear_idx = gl_GlobalInvocationID.x;
            if (linear_idx >= size) return;

            uint idx0 = linear_idx / dim_product_0;
            uint idx1 = linear_idx % dim1;

            uint out_idx = out_offset + idx0 * 3 + idx1 * 1;
            uint in_a_idx = in_a_offset + idx0 * 3 + idx1 * 1;
            uint in_b_idx = in_b_offset + idx0 * 3 + idx1 * 1;

            out_buf.data[out_idx] = in_a.data[in_a_idx] + in_b.data[in_b_idx];
        }
    }.dedent);
}

@("generateElementwiseShader - 2D add transposed")
unittest
{
    auto shader = generateElementwiseShader(
        "in_a.data[in_a_idx] + in_b.data[in_b_idx]",
        2,
        [1, 3],
        [[1, 3], [3, 1]]);
    
    shader.should.equal(q{
        #version 430
        layout(local_size_x = 256) in;

        layout(std430, binding = 0) buffer Output { float data[]; } out_buf;
        layout(std430, binding = 1) buffer InputA { float data[]; } in_a;
        layout(std430, binding = 2) buffer InputB { float data[]; } in_b;

        uniform uint size;
        uniform uint out_offset, in_a_offset, in_b_offset;
        // Dimension sizes
        uniform uint dim1;

        // Dimension products for index calculation
        uint dim_product_0 = dim1;

        void main() {
            uint linear_idx = gl_GlobalInvocationID.x;
            if (linear_idx >= size) return;

            uint idx0 = linear_idx / dim_product_0;
            uint idx1 = linear_idx % dim1;

            uint out_idx = out_offset + idx0 * 1 + idx1 * 3;
            uint in_a_idx = in_a_offset + idx0 * 1 + idx1 * 3;
            uint in_b_idx = in_b_offset + idx0 * 3 + idx1 * 1;

            out_buf.data[out_idx] = in_a.data[in_a_idx] + in_b.data[in_b_idx];
        }
    }.dedent);
}

@("generateElementwiseShader - 1D unary")
unittest
{
    auto shader = generateElementwiseShader(
        "-in_a.data[in_a_idx]",
        1,
        [1],
        [[1]]);
    
    shader.should.equal(q{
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
        }
    }.dedent);
}

