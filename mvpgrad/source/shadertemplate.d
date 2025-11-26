/**
 * Minimal shader template processor.
 * 
 * Syntax: %{name content%}
 * - Finds callback by 'name', passes 'content' and current callbacks
 * - Callback returns replacement string
 * - Callbacks can recursively process content with modified callback sets
 * 
 * All logic (loops, conditionals, etc.) lives in D callbacks, not the processor.
 */
module shadertemplate;

import std.algorithm;
import std.array;
import std.conv;
import std.range;
import std.string;

version (unittest) import dshould;

/// Callback receives content and current callbacks, returns replacement string.
alias Callback = string delegate(string content, Callbacks callbacks);
// Helper to break type cycle
struct Callbacks
{
    Callback[string] callbacks;
    alias this = callbacks;
}

/**
 * Process a template string, replacing %{name content%} with callback results.
 * 
 * Handles nested %{ %} by tracking depth.
 */
string processTemplate(string template_, Callback[string] callbacks)
{
    auto result = appender!string;
    string remaining = template_;
    
    while (true)
    {
        // Find next %{
        auto split = remaining.findSplit("%{");
        result ~= split[0];
        
        if (split[1].empty)
            break;
        
        remaining = split[2];
        
        // Skip leading whitespace and extract callback name
        while (!remaining.empty && remaining[0] == ' ')
            remaining = remaining[1 .. $];
        
        auto nameEnd = remaining.countUntil!(c => c == ' ' || c == '%' || c == '}');
        if (nameEnd < 0) nameEnd = remaining.length;
        
        string name = remaining[0 .. nameEnd];
        remaining = remaining[nameEnd .. $];
        
        // Skip space after name
        if (!remaining.empty && remaining[0] == ' ')
            remaining = remaining[1 .. $];
        
        // Find matching %} with depth tracking for nested templates
        int depth = 1;
        size_t pos = 0;
        while (depth > 0)
        {
            auto idx = remaining[pos .. $].countUntil("%{", "%}");
            if (idx < 0)
                break;
            
            pos += idx;
            if (remaining[pos .. $].startsWith("%{"))
            {
                depth++;
                pos += 2;
            }
            else  // Must be %}
            {
                depth--;
                if (depth == 0) break;
                pos += 2;
            }
        }
        
        string content = remaining[0 .. pos];
        remaining = remaining[pos + 2 .. $];
        
        if (name !in callbacks)
            throw new Exception("Unknown template callback: '" ~ name ~ "'");
        
        result ~= callbacks[name](content, Callbacks(callbacks));
    }
    
    return result.data;
}

// ============================================================================
// Helper functions
// ============================================================================

/**
 * Merge two callback maps, with additions overwriting base.
 * Useful for extending callbacks in loops.
 * 
 * Example:
 *   auto newCb = callbacks.merge(["i": val(idx), "is_last": when(idx == last)]);
 */
Callback[string] merge(Callbacks base, Callback[string] additions)
{
    Callback[string] result;
    foreach (k, v; base)
        result[k] = v;
    foreach (k, v; additions)
        result[k] = v;
    return result;
}

/// ditto - also works with plain AA as base
Callback[string] merge(Callback[string] base, Callback[string] additions)
{
    Callback[string] result;
    foreach (k, v; base)
        result[k] = v;
    foreach (k, v; additions)
        result[k] = v;
    return result;
}

/**
 * Remove leading indentation from a multi-line string.
 * Finds the minimum indentation across all non-empty lines and removes it.
 * Also strips leading/trailing empty lines.
 * 
 * Useful for writing shader templates inline with proper indentation.
 */
string dedent(string text)
{
    const lines = text.chomp.split("\n");
    const prefixLength = lines
        .filter!(line => !line.strip.empty)
        .map!(line => line.until!(c => c != ' ').count)
        .minElement(size_t.max);
    return lines
        .strip!(line => line.strip.empty)
        .map!(line => line.drop(prefixLength))
        .join("\n");
}

// ============================================================================
// Callback factory functions
// ============================================================================

/**
 * Create a value callback that ignores content and returns a fixed value.
 */
Callback val(T)(T value)
{
    string s = value.to!string;
    return (string _, Callbacks __) => s;
}

/**
 * Create a loop callback.
 * Iterates from start to end (exclusive), recursing with varName bound to current index.
 */
Callback loop(string varName, size_t start, size_t end)
{
    return (string content, Callbacks callbacks) {
        auto result = appender!string;
        foreach (idx; start .. end)
        {
            auto newCb = callbacks.merge([varName: val(idx)]);
            result ~= processTemplate(content, newCb);
        }
        return result.data;
    };
}

/**
 * Create a conditional callback.
 * If condition is true, processes content; otherwise returns empty string.
 */
Callback when(bool condition)
{
    return (string content, Callbacks callbacks) {
        if (condition)
            return processTemplate(content, callbacks);
        return "";
    };
}

/**
 * Create a skip callback for use inside loops.
 * If condition is true for current index, skips (returns empty); otherwise processes content.
 * 
 * Usage: Create a lambda that captures the current skip condition.
 */
Callback skipWhen(bool condition)
{
    return (string content, Callbacks callbacks) {
        if (condition)
            return "";
        return processTemplate(content, callbacks);
    };
}

// ============================================================================
// Unit tests
// ============================================================================

@("merge combines callbacks")
unittest
{
    Callback[string] base = ["a": val(1), "b": val(2)];
    auto merged = base.merge(["b": val(20), "c": val(3)]);
    
    assert(merged["a"]("", Callbacks.init) == "1");
    assert(merged["b"]("", Callbacks.init) == "20");  // overwritten
    assert(merged["c"]("", Callbacks.init) == "3");
}

@("dedent removes common indentation")
unittest
{
    auto result = dedent("
        line1
        line2
            indented
        line3
    ");
    assert(result == "line1\nline2\n    indented\nline3", "Got: " ~ result);
}

@("dedent handles already unindented")
unittest
{
    auto result = dedent("line1\nline2");
    assert(result == "line1\nline2", "Got: " ~ result);
}

@("Simple substitution")
unittest
{
    auto result = processTemplate(
        "uniform uint dim%{i%};",
        ["i": val(3)]
    );
    assert(result == "uniform uint dim3;", "Got: " ~ result);
}

@("Loop with substitution")
unittest
{
    auto result = processTemplate(
        "%{loop uniform uint dim%{i%};\n%}",
        ["loop": loop("i", 0, 3)]
    );
    assert(result == "uniform uint dim0;\nuniform uint dim1;\nuniform uint dim2;\n", 
           "Got: " ~ result);
}

@("Nested loops")
unittest
{
    Callbacks cb;
    cb["outer"] = loop("i", 0, 2);
    cb["inner"] = loop("j", 0, 2);
    
    auto result = processTemplate(
        "%{outer [%{i%}: %{inner %{j%}%}]\n%}",
        cb
    );
    assert(result == "[0: 01]\n[1: 01]\n", "Got: " ~ result);
}

@("Conditional")
unittest
{
    auto result1 = processTemplate(
        "A%{cond B%}C",
        ["cond": when(true)]
    );
    assert(result1 == "ABC", "Got: " ~ result1);
    
    auto result2 = processTemplate(
        "A%{cond B%}C",
        ["cond": when(false)]
    );
    assert(result2 == "AC", "Got: " ~ result2);
}

@("Complex shader-like template")
unittest
{
    size_t rank = 3;
    
    auto result = q{
        // Uniforms
        %{for_dims_1 uniform uint dim%{d%};
        %}
        // Strides
        %{for_dims uniform uint stride%{d%};
        %}
    }.dedent.processTemplate([
        "rank": val(rank),
        "for_dims": loop("d", 0, rank),
        "for_dims_1": loop("d", 1, rank),
    ]).strip;
    
    result.should.be(q{
        // Uniforms
        uniform uint dim1;
        uniform uint dim2;

        // Strides
        uniform uint stride0;
        uniform uint stride1;
        uniform uint stride2;
    }.dedent);
}

@("Skip in loop with closure")
unittest
{
    size_t rank = 3;
    size_t axis = 1;
    
    // Create a loop that skips when d == axis
    auto skipLoop = (string content, Callbacks callbacks) {
        auto result = appender!string;
        foreach (d; 0 .. rank)
        {
            if (d == axis) continue;  // Skip axis
            result ~= processTemplate(content, callbacks.merge(["d": val(d)]));
        }
        return result.data;
    };
    
    auto result = processTemplate(
        "%{for_skip dim%{d%} %}",
        ["for_skip": skipLoop]
    );
    assert(result == "dim0 dim2 ", "Got: " ~ result);
}
