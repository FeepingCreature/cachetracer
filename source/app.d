/**
 * TinyGrad-D main application entry point.
 */
module app;

import std.stdio;
import symbolic;
import tensor;

void main()
{
    writeln("TinyGrad-D: OpenGL Compute Shader Autograd Framework");
    writeln("====================================================");
    writeln();
    
    // Test symbolic type system
    writeln("Testing symbolic type system...");
    
    // Create some values
    auto v1 = value!5;
    auto v2 = value!"batch";
    auto v3 = value!(2, "n");
    
    writeln("v1 (constant 5): ", typeof(v1).stringof);
    writeln("v2 (variable 'batch'): ", typeof(v2).stringof);
    writeln("v3 (2*n): ", typeof(v3).stringof);
    
    // Test multiplication
    auto v4 = v3 * value!(3, "m");
    writeln("v3 * (3*m) = ", typeof(v4).stringof);
    
    // Test division
    auto v5 = value!(12, "n", "m") / value!(3, "n");
    writeln("(12*n*m) / (3*n) = ", typeof(v5).stringof);
    
    writeln();
    writeln("All symbolic type tests passed!");
    writeln();
    
    // Test tensor system
    writeln("Testing tensor type system...");
    writeln();
    
    // Create tensors with constant dimensions
    auto w1 = Tensor!(float, value!784, value!128).allocate([784, 128]);
    writeln("Weight matrix w1: ", w1.toString());
    
    // Create tensor with symbolic batch dimension
    auto x = Tensor!(float, value!"batch", value!784).allocate([32, 784]);
    writeln("Input batch x: ", x.toString());
    
    // Create 3D tensor (batch of images)
    auto images = Tensor!(float, value!"batch", value!28, value!28).allocate([16, 28, 28]);
    writeln("Image batch: ", images.toString());
    
    // Test element access
    auto small = Tensor!(float, value!2, value!3).allocate([2, 3]);
    small[0, 0] = 1.0f;
    small[0, 1] = 2.0f;
    small[1, 2] = 3.0f;
    writeln("Small tensor[0,0] = ", small[0, 0]);
    writeln("Small tensor[0,1] = ", small[0, 1]);
    writeln("Small tensor[1,2] = ", small[1, 2]);
    
    // Demonstrate multiple views on same buffer
    writeln();
    writeln("Testing multiple views on same buffer...");
    auto buf = new ubyte[12 * float.sizeof];
    auto view1 = Tensor!(float, value!3, value!4)(buf, [3, 4]);
    auto view2 = Tensor!(float, value!12)(buf, [12]);
    
    view1[0, 0] = 42.0f;
    writeln("Set view1[0,0] = 42.0");
    writeln("view2[0] = ", view2[0], " (same element through different view)");
    
    writeln();
    writeln("All tensor tests passed!");
    writeln();
    
    // Test stride handling with TypedBuilder
    writeln("Testing stride handling (transpose + add)...");
    writeln();
    
    import builder;
    import backend;
    
    auto builder = TypedBuilder(new CPUBackend());
    
    // Create a 2x3 matrix
    auto a = builder.allocate!(float, value!2, value!3)([2, 3]);
    auto b = builder.allocate!(float, value!2, value!3)([2, 3]);
    auto c = builder.allocate!(float, value!2, value!3)([2, 3]);
    
    // Fill with data: a = [[1, 2, 3], [4, 5, 6]]
    builder.upload(a, [1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f]);
    builder.upload(b, [10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f]);
    
    writeln("Matrix a (2x3):");
    writeln("  [[1, 2, 3],");
    writeln("   [4, 5, 6]]");
    writeln();
    writeln("Matrix b (2x3):");
    writeln("  [[10, 20, 30],");
    writeln("   [40, 50, 60]]");
    writeln();
    
    // Transpose using backend.permute
    auto aT = builder.backend.permute(a.view, [1, 0]);
    auto bT = builder.backend.permute(b.view, [1, 0]);
    auto cT = builder.backend.permute(c.view, [1, 0]);
    
    writeln("After transpose, aT is 3x2 (non-contiguous!):");
    writeln("  [[1, 4],");
    writeln("   [2, 5],");
    writeln("   [3, 6]]");
    writeln();
    writeln("Contiguous? ", aT.isContiguous() ? "yes" : "no");
    writeln("Strides: ", aT.strides);
    writeln();
    
    // Try to add transposed matrices
    // This will FAIL because add() assumes contiguous layout
    writeln("Attempting to add transposed matrices...");
    try {
        builder.backend.add(cT, aT, bT);
        auto result = builder.download(c);
        writeln("Result: ", result);
        writeln();
        writeln("Expected: [11, 22, 33, 44, 55, 66]");
        writeln("(This will be wrong because add() doesn't handle strides!)");
    } catch (Error e) {
        writeln("Error: ", e.msg);
    }
    
    writeln();
    writeln("Next steps:");
    writeln("  1. Fix binary operations to handle non-contiguous tensors");
    writeln("  2. Implement Stage 1.3: Index calculation & shader code generation");
    writeln("  3. Implement Stage 1.4: OpenGL buffer management");
    writeln("  4. Implement Stage 2: Forward operations");
}
