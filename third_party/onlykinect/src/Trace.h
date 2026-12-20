#ifndef TRACE_H
#define TRACE_H

#ifdef ONLYKINECT_TRACE

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

class TraceJson {
    public:
        void Clear() { out.clear(); first.clear(); }
        std::string Take() { std::string text; text.swap(out); first.clear(); return text; }
        bool Empty() const { return out.empty(); }

        void BeginObject(const char* key = nullptr) { Open(key, '{'); }
        void EndObject() { Close('}'); }
        void BeginArray(const char* key = nullptr) { Open(key, '['); }
        void EndArray() { Close(']'); }

        void Num(const char* key, double value, int decimals = 2) { Key(key); char b[40]; std::snprintf(b, sizeof(b), "%.*f", decimals, std::isfinite(value) ? value : 0.0); out += b; }
        void Int(const char* key, long long value) { Key(key); char b[32]; std::snprintf(b, sizeof(b), "%lld", value); out += b; }
        void Bool(const char* key, bool value) { Key(key); out += value ? "true" : "false"; }
        void Str(const char* key, const char* value) {
            Key(key);
            out += '"';
            for (const char* c = value ? value : ""; *c; ++c) { if (*c == '"' || *c == '\\') out += '\\'; out += (*c >= 32) ? *c : ' '; }
            out += '"';
        }
        template <typename V> void Vec(const char* key, const V& v, int decimals = 1) {
            Key(key);
            char b[96];
            std::snprintf(b, sizeof(b), "[%.*f,%.*f,%.*f]", decimals, finite(v.x), decimals, finite(v.y), decimals, finite(v.z));
            out += b;
        }
        void Raw(const char* key, const std::string& json) { Key(key); out += json; }
        void Floats(const char* key, const float* values, int count, int decimals = 2) {
            Key(key);
            out += '[';
            for (int i = 0; i < count; ++i) { char b[40]; std::snprintf(b, sizeof(b), "%s%.*f", i ? "," : "", decimals, finite(values[i])); out += b; }
            out += ']';
        }

    private:
        static double finite(double v) { return std::isfinite(v) ? v : 0.0; }
        void Comma() { if (!first.empty()) { if (first.back()) first.back() = false; else out += ','; } }
        void Key(const char* key) {
            Comma();
            if (key) { out += '"'; out += key; out += "\":"; }
        }
        void Open(const char* key, char bracket) { Key(key); out += bracket; first.push_back(true); }
        void Close(char bracket) { out += bracket; if (!first.empty()) first.pop_back(); }

        std::string out;
        std::vector<bool> first;
};

#define TRACE(...) do { if (traceJson) { __VA_ARGS__; } } while (0)
#define TRACE_LOCAL(...) do { __VA_ARGS__; } while (0)

#else

#define TRACE(...) do { } while (0)
#define TRACE_LOCAL(...) do { } while (0)

#endif
#endif
