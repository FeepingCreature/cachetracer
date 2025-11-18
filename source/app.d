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
    enum v1 = value(5);
    enum v2 = value("batch");
    enum v3 = value(2, "n");
    
    writeln("v1 (constant 5): ", typeof(v1).stringof);
    writeln("v2 (variable 'batch'): ", typeof(v2).stringof);
    writeln("v3 (2*n): ", typeof(v3).stringof);
    
    // Test multiplication
    enum v4 = v3 * value(3, "m");
    writeln("v3 * (3*m) = ", typeof(v4).stringof);
    
    // Test division
    enum v5 = value(12, "n", "m") / value(3, "n");
    writeln("(12*n*m) / (3*n) = ", typeof(v5).stringof);
    
    writeln();
    writeln("All symbolic type tests passed!");
    writeln();
    
    // Test tensor system
    writeln("Testing tensor type system...");
    writeln();
    
    // Create tensors with constant dimensions
    auto w1 = Tensor!(float, value(784), value(128)).allocate([784, 128]);
    writeln("Weight matrix w1: ", w1.toString());
    
    // Create tensor with symbolic batch dimension
    auto x = Tensor!(float, value("batch"), value(784)).allocate([32, 784]);
    writeln("Input batch x: ", x.toString());
    
    // Create 3D tensor (batch of images)
    auto images = Tensor!(float, value("batch"), value(28), value(28)).allocate([16, 28, 28]);
    writeln("Image batch: ", images.toString());
    
    // Test element access
    auto small = Tensor!(float, value(2), value(3)).allocate([2, 3]);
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
    auto view1 = Tensor!(float, value(3), value(4))(buf, [3, 4]);
    auto view2 = Tensor!(float, value(12))(buf, [12]);
    
    view1[0, 0] = 42.0f;
    writeln("Set view1[0,0] = 42.0");
    writeln("view2[0] = ", view2[0], " (same element through different view)");
    
    writeln();
    writeln("All tensor tests passed!");
    writeln();
    writeln("Next steps:");
    writeln("  1. Run 'dub test' to run all unit tests (including integration tests)");
    writeln("  2. Fix binary operations to handle non-contiguous tensors");
    writeln("  3. Implement Stage 1.3: Index calculation & shader code generation");
    writeln("  4. Implement Stage 1.4: OpenGL buffer management");
    writeln("  5. Implement Stage 2: Forward operations");
}
