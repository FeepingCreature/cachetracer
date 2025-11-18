# PREP: Compile-Time Symbolic Type System for Shape Safety

## Overview
Before implementing the main tensor framework, we need a compile-time symbolic math system that ensures shape correctness at compile time. This uses D's CTFE capabilities to create a "dependent type" system using symbolic values.

## Core Concept: Value Type

### Basic Structure
```d
struct Value(Args...)
```

Where `Args` can be:
- **Integer literals**: `Value!5` represents the constant 5
- **String variables**: `Value!"foo"` represents the symbolic variable "foo"
- **Multiple arguments**: `Value!(4, "foo", "bar")` represents `4 * foo * bar`

### Key Properties
1. **Multiplicative representation**: All values are products of integers and variables
2. **Compile-time evaluation**: All operations happen at compile time
3. **Type-level equality**: Two `Value` types are equal iff they have the same canonical form
4. **Limited operations**: Only operations that preserve the multiplicative form are allowed

## Allowed Operations

### ✅ Multiplication
```d
Value!(2, "n") * Value!(3, "m") = Value!(6, "n", "m")
Value!4 * Value!"batch" = Value!(4, "batch")
```

### ✅ Division (with cancellation)
```d
Value!(4, "foo") / Value!"foo" = Value!4
Value!(12, "n", "m") / Value!(3, "n") = Value!(4, "m")
Value!"batch" / Value!"batch" = Value!1
```

**Compile-time error** if division doesn't cancel:
```d
Value!"foo" / Value!"bar"  // ERROR: Cannot divide foo by bar
Value!5 / Value!7          // ERROR: Non-integer result
```

### ✅ Addition/Subtraction (only for equal types)
```d
Value!(2, "n") + Value!(3, "n") = Value!(5, "n")  // Same variables
Value!4 + Value!3 = Value!7                        // Both constants
```

**Compile-time error** for incompatible types:
```d
Value!"foo" + Value!"bar"  // ERROR: Cannot add different symbolic values
Value!(2, "n") + Value!3   // ERROR: Cannot add symbolic and constant
```

### ✅ Comparison (equality check)
```d
static assert(Value!(4, "n") == Value!(4, "n"));
static assert(Value!(2, "n") != Value!(3, "n"));
```

### ✅ Integer scaling
```d
Value!"n" * 2 = Value!(2, "n")
Value!(3, "batch") * 4 = Value!(12, "batch")
```

## Canonical Form

All `Value` types are automatically normalized to canonical form:
1. **Sort variables alphabetically**: `Value!("z", "a")` → `Value!("a", "z")`
2. **Combine integer coefficients**: `Value!(2, 3, "n")` → `Value!(6, "n")`
3. **Remove coefficient of 1**: `Value!(1, "n")` → `Value!"n"`
4. **Represent pure 1**: `Value!1` (no variables)

## Implementation Strategy

### Phase 1: Basic Value Type
**File**: `source/symbolic.d`

- [ ] `struct Value(Args...)`
  - Template parameter validation
  - Canonical form normalization
  - String representation for debugging

- [ ] Helper templates:
  - `isInteger(T)` - Check if T is an integer literal
  - `isVariable(T)` - Check if T is a string variable
  - `canonicalize(Args...)` - Normalize to canonical form

### Phase 2: Arithmetic Operations
- [ ] `opBinary!"*"` - Multiplication
- [ ] `opBinary!"/"` - Division with cancellation check
- [ ] `opBinary!"+"` - Addition (equality check)
- [ ] `opBinary!"-"` - Subtraction (equality check)
- [ ] `opEquals` - Type equality

### Phase 3: Advanced Features
- [ ] `substitute(string var, int value)` - Replace variable with constant
- [ ] `hasVariable(string var)` - Check if variable is present
- [ ] `coefficient()` - Extract integer coefficient
- [ ] `variables()` - Get list of variables

## Usage in Tensor Types

### Tensor Shape Definition
```d
struct Tensor(T, Shapes...)
{
    // Shapes is a tuple of Value types
    // Example: Tensor!(float, Value!"batch", Value!(784), Value!(10, "hidden"))
    
    static foreach (i, Shape; Shapes) {
        static assert(is(Shape : Value!Args, Args...), 
                     "Shape must be a Value type");
    }
}
```

### Operation Type Checking
```d
// Matrix multiplication: (batch, m, n) × (batch, n, k) → (batch, m, k)
auto matmul(T, B, M, N, K)(
    Tensor!(T, B, M, N) a,
    Tensor!(T, B, N, K) b
) {
    // N must match - this is checked at compile time by type system!
    return Tensor!(T, B, M, K)();
}

// Example usage:
auto a = Tensor!(float, Value!"batch", Value!784, Value!128)();
auto b = Tensor!(float, Value!"batch", Value!128, Value!10)();
auto c = matmul(a, b);  // Type: Tensor!(float, Value!"batch", Value!784, Value!10)

// This would fail at compile time:
auto d = Tensor!(float, Value!"batch", Value!256, Value!10)();
auto e = matmul(a, d);  // ERROR: Value!128 != Value!256
```

### Broadcasting
```d
// Add: (batch, n) + (n) → (batch, n)
auto add(T, B, N)(
    Tensor!(T, B, N) a,
    Tensor!(T, N) b
) {
    // b broadcasts to match a's batch dimension
    return Tensor!(T, B, N)();
}
```

### Reshape Operations
```d
// Reshape: (batch, 28, 28) → (batch, 784)
auto reshape(T, B)(
    Tensor!(T, B, Value!28, Value!28) input
) {
    // 28 * 28 = 784, checked at compile time
    static assert(Value!28 * Value!28 == Value!784);
    return Tensor!(T, B, Value!784)();
}
```

## Benefits

### 1. Compile-Time Shape Checking
```d
auto w1 = Tensor!(float, Value!784, Value!128)();
auto w2 = Tensor!(float, Value!256, Value!10)();
auto result = matmul(w1, w2);  // ERROR: 128 != 256
```

### 2. Symbolic Batch Sizes
```d
// Works for any batch size
auto forward(T, B)(Tensor!(T, B, Value!784) input) {
    auto w1 = Tensor!(T, Value!784, Value!128)();
    auto h1 = matmul(input, w1);  // Type: Tensor!(T, B, Value!128)
    return h1;
}
```

### 3. Gradient Shape Verification
```d
// If forward: (B, M, N) × (B, N, K) → (B, M, K)
// Then backward must produce:
//   grad_a: (B, M, N)
//   grad_b: (B, N, K)
// This is enforced by the type system!
```

### 4. Automatic Documentation
```d
// Function signature tells you exactly what shapes are expected
auto conv2d(T, B, C_in, H, W, C_out, K)(
    Tensor!(T, B, C_in, H, W) input,
    Tensor!(T, C_out, C_in, K, K) kernel
) -> Tensor!(T, B, C_out, H - K + Value!1, W - K + Value!1)
```

## Limitations (By Design)

### Cannot Express
1. **Non-multiplicative relationships**: `n + m` as a dimension
2. **Division without cancellation**: `n / m` where m doesn't divide n
3. **Dynamic shapes**: All shapes must be known at compile time (or symbolic)

### Workarounds
1. **Use separate dimensions**: Instead of `n + m`, use two separate dimensions
2. **Use runtime checks**: For truly dynamic shapes, fall back to runtime validation
3. **Use symbolic variables**: `Value!"n"` can represent any runtime value

## Example: Full MLP Type Safety

```d
// Define network architecture at type level
struct MLP(T, B) {
    Tensor!(T, Value!784, Value!128) w1;
    Tensor!(T, Value!128) b1;
    Tensor!(T, Value!128, Value!64) w2;
    Tensor!(T, Value!64) b2;
    Tensor!(T, Value!64, Value!10) w3;
    Tensor!(T, Value!10) b3;
    
    auto forward(Tensor!(T, B, Value!784) input) {
        auto h1 = relu(matmul(input, w1) + b1);  // (B, 128)
        auto h2 = relu(matmul(h1, w2) + b2);     // (B, 64)
        auto out = matmul(h2, w3) + b3;          // (B, 10)
        return out;
    }
}

// Usage
auto mlp = MLP!(float, Value!"batch")();
auto input = Tensor!(float, Value!"batch", Value!784)();
auto output = mlp.forward(input);  // Type: Tensor!(float, Value!"batch", Value!10)

// This would fail at compile time:
auto bad_input = Tensor!(float, Value!"batch", Value!256)();
mlp.forward(bad_input);  // ERROR: Value!784 != Value!256
```

## Testing Strategy

### Unit Tests
```d
unittest {
    // Basic operations
    static assert(Value!5 * Value!3 == Value!15);
    static assert(Value!"n" * Value!"m" == Value!("m", "n"));  // Canonical order
    
    // Division
    static assert(Value!(6, "n") / Value!2 == Value!(3, "n"));
    static assert(Value!(4, "n") / Value!"n" == Value!4);
    
    // Addition (same type)
    static assert(Value!(2, "n") + Value!(3, "n") == Value!(5, "n"));
    
    // Compile-time errors (these should not compile)
    // static assert(Value!"n" / Value!"m");  // ERROR
    // static assert(Value!"n" + Value!"m");  // ERROR
}
```

### Integration Tests
```d
unittest {
    // Matrix multiply type checking
    auto a = Tensor!(float, Value!2, Value!3)();
    auto b = Tensor!(float, Value!3, Value!4)();
    auto c = matmul(a, b);
    static assert(is(typeof(c) == Tensor!(float, Value!2, Value!4)));
}
```

## Implementation Priority

1. **Phase 1** (Critical): Basic Value type with multiplication
2. **Phase 2** (Critical): Division with cancellation
3. **Phase 3** (Important): Addition/subtraction with equality check
4. **Phase 4** (Nice-to-have): Advanced features (substitute, etc.)

## Success Criteria

- [ ] Can represent constants: `Value!5`
- [ ] Can represent variables: `Value!"batch"`
- [ ] Can represent products: `Value!(4, "n", "m")`
- [ ] Multiplication works correctly
- [ ] Division cancels variables correctly
- [ ] Division fails at compile time for non-cancellable cases
- [ ] Addition works for equal types
- [ ] Addition fails at compile time for different types
- [ ] All operations produce canonical form
- [ ] Can use in Tensor type signatures
- [ ] Compile-time errors are clear and helpful

## Next Steps

After implementing this symbolic type system:
1. Update PLAN.md to use `Value` types in tensor signatures
2. Implement tensor types with shape checking
3. Implement operations with automatic shape verification
4. Add gradient shape checking in autograd system

---

This symbolic type system is the foundation that makes the entire framework type-safe. It's worth investing time to get it right before proceeding with the main implementation.
