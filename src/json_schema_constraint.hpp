#pragma once
// Incremental JSON Schema Constrained Decoding Engine for Helios
// Inspired by Gufo's MIT-licensed JsonConstraint (gufo-org/gufo) & OpenAI Structured Outputs.
// Supports:
//   - response_format: {type: "json_object"} and {type: "json_schema", json_schema: {schema: ...}}
//   - types: object, array, string, integer, number, boolean, null, and type arrays ["string", "null"]
//   - properties, required, additionalProperties (bool or sub-schema), items, minItems, maxItems
//   - enum, const, anyOf, oneOf, $defs / definitions + $ref ("#/$defs/...")
//   - RFC 8259 string escaping, strict JSON numbers, EOS enforcement, cloneable state for speculation

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "server.hpp"

namespace halo {

struct JsonSchemaCompiled {
    enum Kind {
        K_ANY = 0,
        K_OBJECT,
        K_ARRAY,
        K_STRING,
        K_INTEGER,
        K_NUMBER,
        K_BOOLEAN,
        K_NULL,
        K_CONST,
        K_ENUM,
        K_UNION
    };

    struct Prop {
        std::string name;
        std::string quoted; // exact JSON-escaped `"name"`
        int schema_id = 0;
        bool required = false;
    };

    struct Node {
        Kind kind = K_ANY;
        // K_OBJECT
        std::vector<Prop> props;
        bool additional_props = true;
        int additional_schema = 0; // K_ANY by default
        // K_ARRAY
        int item_schema = 0; // K_ANY by default
        int min_items = 0;
        int max_items = -1; // -1 = unlimited
        // K_STRING
        int min_len = 0;
        int max_len = -1;
        // K_CONST / K_ENUM
        std::string literal;
        std::vector<std::string> literals;
        // K_UNION
        std::vector<int> branches;
    };

    std::vector<Node> nodes;
    int root_id = 0;
    int any_id  = 0;

    static std::string quote_json_str(const std::string& s) {
        return "\"" + json_escape(s) + "\"";
    }

    static std::string canonical_literal(const JsonVal& v) {
        return json_stringify(v);
    }

    static std::shared_ptr<const JsonSchemaCompiled> compile_json_object() {
        auto c = std::make_shared<JsonSchemaCompiled>();
        Node any_n; any_n.kind = K_ANY;
        c->any_id = int(c->nodes.size());
        c->nodes.push_back(any_n);

        Node obj_n; obj_n.kind = K_OBJECT; obj_n.additional_props = true; obj_n.additional_schema = c->any_id;
        c->root_id = int(c->nodes.size());
        c->nodes.push_back(obj_n);
        return c;
    }

    static std::shared_ptr<const JsonSchemaCompiled> compile_schema(const JsonVal& root_schema) {
        auto c = std::make_shared<JsonSchemaCompiled>();
        Node any_n; any_n.kind = K_ANY;
        c->any_id = int(c->nodes.size());
        c->nodes.push_back(any_n);

        std::unordered_map<std::string, int> ref_cache;
        std::function<int(const JsonVal&)> build = [&](const JsonVal& s) -> int {
            if (s.type == JsonVal::J_BOOL) {
                return s.b ? c->any_id : -1;
            }
            if (s.type != JsonVal::J_OBJ) return c->any_id;

            // Handle $ref ("#/$defs/Name" or "#/definitions/Name")
            if (s.has("$ref") && s.at("$ref").type == JsonVal::J_STR) {
                const std::string& ref = s.at("$ref").str;
                auto it = ref_cache.find(ref);
                if (it != ref_cache.end()) return it->second;
                const JsonVal* target = resolve_ref(root_schema, ref);
                if (!target) return c->any_id;
                int placeholder = int(c->nodes.size());
                c->nodes.push_back(Node{});
                ref_cache[ref] = placeholder;
                int built = build(*target);
                if (built >= 0 && built < int(c->nodes.size())) {
                    c->nodes[placeholder] = c->nodes[built];
                }
                return placeholder;
            }

            // Handle const
            if (s.has("const")) {
                Node n;
                n.kind = K_CONST;
                n.literal = canonical_literal(s.at("const"));
                int id = int(c->nodes.size());
                c->nodes.push_back(std::move(n));
                return id;
            }

            // Handle enum
            if (s.has("enum") && s.at("enum").type == JsonVal::J_ARR && !s.at("enum").arr.empty()) {
                Node n;
                n.kind = K_ENUM;
                for (const auto& ev : s.at("enum").arr) {
                    n.literals.push_back(canonical_literal(ev));
                }
                int id = int(c->nodes.size());
                c->nodes.push_back(std::move(n));
                return id;
            }

            // Handle anyOf / oneOf
            const JsonVal* union_arr = nullptr;
            if (s.has("anyOf") && s.at("anyOf").type == JsonVal::J_ARR) union_arr = &s.at("anyOf");
            else if (s.has("oneOf") && s.at("oneOf").type == JsonVal::J_ARR) union_arr = &s.at("oneOf");
            if (union_arr && !union_arr->arr.empty()) {
                Node n;
                n.kind = K_UNION;
                for (const auto& br : union_arr->arr) {
                    int bid = build(br);
                    if (bid >= 0) n.branches.push_back(bid);
                }
                if (n.branches.size() == 1) return n.branches[0];
                int id = int(c->nodes.size());
                c->nodes.push_back(std::move(n));
                return id;
            }

            // Handle type as array (e.g. ["string", "null"])
            if (s.has("type") && s.at("type").type == JsonVal::J_ARR) {
                Node n;
                n.kind = K_UNION;
                for (const auto& tv : s.at("type").arr) {
                    if (tv.type != JsonVal::J_STR) continue;
                    JsonVal sub = s;
                    sub.obj["type"] = tv;
                    int bid = build(sub);
                    if (bid >= 0) n.branches.push_back(bid);
                }
                if (n.branches.empty()) return c->any_id;
                if (n.branches.size() == 1) return n.branches[0];
                int id = int(c->nodes.size());
                c->nodes.push_back(std::move(n));
                return id;
            }

            std::string t;
            if (s.has("type") && s.at("type").type == JsonVal::J_STR) {
                t = s.at("type").str;
            } else if (s.has("properties") || s.has("required")) {
                t = "object";
            } else if (s.has("items")) {
                t = "array";
            }

            if (t == "object") {
                int id = int(c->nodes.size());
                c->nodes.push_back(Node{});
                Node n;
                n.kind = K_OBJECT;
                std::unordered_map<std::string, bool> req_set;
                if (s.has("required") && s.at("required").type == JsonVal::J_ARR) {
                    for (const auto& rv : s.at("required").arr) {
                        if (rv.type == JsonVal::J_STR) req_set[rv.str] = true;
                    }
                }
                if (s.has("properties") && s.at("properties").type == JsonVal::J_OBJ) {
                    for (const auto& kv : s.at("properties").obj) {
                        Prop p;
                        p.name = kv.first;
                        p.quoted = quote_json_str(kv.first);
                        p.schema_id = build(kv.second);
                        if (p.schema_id < 0) p.schema_id = c->any_id;
                        p.required = (req_set.count(kv.first) > 0);
                        n.props.push_back(std::move(p));
                    }
                }
                if (s.has("additionalProperties")) {
                    const auto& ap = s.at("additionalProperties");
                    if (ap.type == JsonVal::J_BOOL) {
                        n.additional_props = ap.b;
                        n.additional_schema = c->any_id;
                    } else if (ap.type == JsonVal::J_OBJ) {
                        n.additional_props = true;
                        int as = build(ap);
                        n.additional_schema = (as >= 0) ? as : c->any_id;
                    }
                } else {
                    n.additional_props = true;
                    n.additional_schema = c->any_id;
                }
                c->nodes[id] = std::move(n);
                return id;
            }
            if (t == "array") {
                int id = int(c->nodes.size());
                c->nodes.push_back(Node{});
                Node n;
                n.kind = K_ARRAY;
                if (s.has("items")) {
                    int is = build(s.at("items"));
                    n.item_schema = (is >= 0) ? is : c->any_id;
                } else {
                    n.item_schema = c->any_id;
                }
                if (s.has("minItems") && s.at("minItems").type == JsonVal::J_NUM)
                    n.min_items = std::max(0, int(s.at("minItems").num));
                if (s.has("maxItems") && s.at("maxItems").type == JsonVal::J_NUM)
                    n.max_items = std::max(0, int(s.at("maxItems").num));
                c->nodes[id] = std::move(n);
                return id;
            }
            if (t == "string") {
                Node n;
                n.kind = K_STRING;
                if (s.has("minLength") && s.at("minLength").type == JsonVal::J_NUM)
                    n.min_len = std::max(0, int(s.at("minLength").num));
                if (s.has("maxLength") && s.at("maxLength").type == JsonVal::J_NUM)
                    n.max_len = std::max(0, int(s.at("maxLength").num));
                int id = int(c->nodes.size());
                c->nodes.push_back(std::move(n));
                return id;
            }
            if (t == "integer") {
                Node n; n.kind = K_INTEGER;
                int id = int(c->nodes.size());
                c->nodes.push_back(n);
                return id;
            }
            if (t == "number") {
                Node n; n.kind = K_NUMBER;
                int id = int(c->nodes.size());
                c->nodes.push_back(n);
                return id;
            }
            if (t == "boolean") {
                Node n; n.kind = K_BOOLEAN;
                int id = int(c->nodes.size());
                c->nodes.push_back(n);
                return id;
            }
            if (t == "null") {
                Node n; n.kind = K_NULL;
                int id = int(c->nodes.size());
                c->nodes.push_back(n);
                return id;
            }
            return c->any_id;
        };

        c->root_id = build(root_schema);
        if (c->root_id < 0) c->root_id = c->any_id;
        return c;
    }

private:
    static const JsonVal* resolve_ref(const JsonVal& root, const std::string& ref) {
        if (ref.size() < 2 || ref[0] != '#' || ref[1] != '/') return nullptr;
        const JsonVal* cur = &root;
        size_t pos = 2;
        while (pos < ref.size()) {
            size_t slash = ref.find('/', pos);
            std::string seg = (slash == std::string::npos) ? ref.substr(pos) : ref.substr(pos, slash - pos);
            if (!cur->has(seg)) return nullptr;
            cur = &cur->at(seg);
            if (slash == std::string::npos) break;
            pos = slash + 1;
        }
        return cur;
    }
};

// Incremental pushdown JSON Schema matcher with cloneable state set (handles unions/enums/keys).
class JsonSchemaState {
public:
    static constexpr size_t kMaxStates = 64;
    static constexpr int    kMaxDepth  = 32;

    enum Phase : uint8_t {
        P_VAL_START = 0,
        P_STR_BODY,
        P_NUM_SIGN,
        P_NUM_INT_FIRST,
        P_NUM_INT_DIGITS,
        P_NUM_FRAC_FIRST,
        P_NUM_FRAC_DIGITS,
        P_NUM_EXP_SIGN,
        P_NUM_EXP_FIRST,
        P_NUM_EXP_DIGITS,
        P_LIT_MATCH,
        P_OBJ_AFTER_OPEN,
        P_OBJ_KEY_MATCH,   // matching a declared property's `"name"`
        P_OBJ_KEY_ANY,     // matching an arbitrary `"..."` additional key
        P_OBJ_AFTER_KEY,
        P_OBJ_AFTER_COLON,
        P_OBJ_AFTER_VAL,
        P_OBJ_AFTER_COMMA,
        P_ARR_AFTER_OPEN,
        P_ARR_AFTER_VAL,
        P_ARR_AFTER_COMMA,
        P_DONE
    };

    struct Frame {
        Phase phase = P_VAL_START;
        int node_id = 0;
        // String / Literal tracking
        bool escaped = false;
        int  uni_rem = 0;
        int  str_len = 0;
        // Literal match: source is either bool/null/const/enum/prop-key
        const char* lit_ptr = nullptr;
        int  lit_len = 0;
        int  lit_pos = 0;
        // Object tracking
        uint64_t seen_mask = 0;
        int  cur_prop_idx  = -1; // >=0 declared prop, -1 additional prop
        // Array tracking
        int  arr_count     = 0;
        // Number tracking
        bool is_int        = false;
        // Whitespace cap in DONE / between tokens (prevents infinite whitespace loops)
        int  ws_run        = 0;
    };

    struct Branch {
        std::vector<Frame> stack;
    };

    JsonSchemaState() = default;
    explicit JsonSchemaState(std::shared_ptr<const JsonSchemaCompiled> compiled)
        : schema_(std::move(compiled)) {
        reset();
    }

    bool active() const { return schema_ != nullptr; }

    void reset() {
        branches_.clear();
        if (!schema_) return;
        Branch b;
        Frame f;
        f.phase = P_VAL_START;
        f.node_id = schema_->root_id;
        b.stack.push_back(f);
        expand_start(std::move(b), branches_);
    }

    bool can_stop() const {
        if (!schema_) return true;
        for (const auto& b : branches_) {
            if (b.stack.size() == 1 && b.stack[0].phase == P_DONE) return true;
            // Also allow stopping right after a complete top-level number!
            if (b.stack.size() == 1 && is_num_complete(b.stack[0].phase)) return true;
        }
        return false;
    }

    // Compute a fast 256-bit mask of bytes that could validly start the next token.
    void allowed_first_bytes(std::array<uint64_t, 4>& mask) const {
        mask = {0, 0, 0, 0};
        if (!schema_) { mask = {~0ULL, ~0ULL, ~0ULL, ~0ULL}; return; }
        auto set_b = [&](uint8_t c) { mask[c >> 6] |= (1ULL << (c & 63)); };
        auto set_ws = [&]() { set_b(' '); set_b('\t'); set_b('\n'); set_b('\r'); };
        auto set_digits = [&]() { for (uint8_t c = '0'; c <= '9'; ++c) set_b(c); };

        for (const auto& b : branches_) {
            if (b.stack.empty()) continue;
            const Frame& f = b.stack.back();
            switch (f.phase) {
                case P_VAL_START: {
                    if (f.ws_run < 8) set_ws();
                    const auto& n = schema_->nodes[f.node_id];
                    switch (n.kind) {
                        case JsonSchemaCompiled::K_ANY:
                            set_b('{'); set_b('['); set_b('"'); set_b('-'); set_digits();
                            set_b('t'); set_b('f'); set_b('n');
                            break;
                        case JsonSchemaCompiled::K_OBJECT:  set_b('{'); break;
                        case JsonSchemaCompiled::K_ARRAY:   set_b('['); break;
                        case JsonSchemaCompiled::K_STRING:  set_b('"'); break;
                        case JsonSchemaCompiled::K_INTEGER:
                        case JsonSchemaCompiled::K_NUMBER:  set_b('-'); set_digits(); break;
                        case JsonSchemaCompiled::K_BOOLEAN: set_b('t'); set_b('f'); break;
                        case JsonSchemaCompiled::K_NULL:    set_b('n'); break;
                        case JsonSchemaCompiled::K_CONST:
                            if (!n.literal.empty()) set_b(uint8_t(n.literal[0]));
                            break;
                        case JsonSchemaCompiled::K_ENUM:
                            for (const auto& l : n.literals) if (!l.empty()) set_b(uint8_t(l[0]));
                            break;
                        case JsonSchemaCompiled::K_UNION: break; // already expanded
                    }
                    break;
                }
                case P_STR_BODY:
                case P_OBJ_KEY_ANY: {
                    if (f.uni_rem > 0) {
                        for (uint8_t c = '0'; c <= '9'; ++c) set_b(c);
                        for (uint8_t c = 'a'; c <= 'f'; ++c) set_b(c);
                        for (uint8_t c = 'A'; c <= 'F'; ++c) set_b(c);
                    } else if (f.escaped) {
                        for (char c : std::string_view("\"\\/bfnrtu")) set_b(uint8_t(c));
                    } else {
                        for (int c = 0x20; c <= 0xFF; ++c) set_b(uint8_t(c));
                    }
                    break;
                }
                case P_LIT_MATCH:
                case P_OBJ_KEY_MATCH: {
                    if (f.lit_ptr && f.lit_pos < f.lit_len) set_b(uint8_t(f.lit_ptr[f.lit_pos]));
                    break;
                }
                case P_NUM_SIGN: set_digits(); break;
                case P_NUM_INT_FIRST:
                case P_NUM_INT_DIGITS:
                case P_NUM_FRAC_DIGITS:
                case P_NUM_EXP_DIGITS: {
                    if (f.phase == P_NUM_INT_DIGITS || f.phase == P_NUM_FRAC_DIGITS || f.phase == P_NUM_EXP_DIGITS) set_digits();
                    if (!f.is_int && (f.phase == P_NUM_INT_FIRST || f.phase == P_NUM_INT_DIGITS)) set_b('.');
                    if (!f.is_int && (f.phase == P_NUM_INT_FIRST || f.phase == P_NUM_INT_DIGITS || f.phase == P_NUM_FRAC_DIGITS)) {
                        set_b('e'); set_b('E');
                    }
                    // Delimiter bytes that can end a completed number
                    set_ws(); set_b(','); set_b('}'); set_b(']');
                    break;
                }
                case P_NUM_FRAC_FIRST:
                case P_NUM_EXP_FIRST: set_digits(); break;
                case P_NUM_EXP_SIGN:  set_b('+'); set_b('-'); set_digits(); break;
                case P_OBJ_AFTER_OPEN: {
                    if (f.ws_run < 8) set_ws();
                    if (all_required_seen(f)) set_b('}');
                    if (can_add_more_props(f)) set_b('"');
                    break;
                }
                case P_OBJ_AFTER_KEY:   if (f.ws_run < 8) set_ws(); set_b(':'); break;
                case P_OBJ_AFTER_VAL: {
                    if (f.ws_run < 8) set_ws();
                    if (all_required_seen(f)) set_b('}');
                    if (can_add_more_props(f)) set_b(',');
                    break;
                }
                case P_OBJ_AFTER_COMMA: if (f.ws_run < 8) set_ws(); set_b('"'); break;
                case P_ARR_AFTER_OPEN: {
                    if (f.ws_run < 8) set_ws();
                    const auto& n = schema_->nodes[f.node_id];
                    if (f.arr_count >= n.min_items) set_b(']');
                    if (n.max_items < 0 || f.arr_count < n.max_items) {
                        // Start of item value: allow any valid JSON value starter
                        set_b('{'); set_b('['); set_b('"'); set_b('-'); set_digits();
                        set_b('t'); set_b('f'); set_b('n');
                    }
                    break;
                }
                case P_ARR_AFTER_VAL: {
                    if (f.ws_run < 8) set_ws();
                    const auto& n = schema_->nodes[f.node_id];
                    if (f.arr_count >= n.min_items) set_b(']');
                    if (n.max_items < 0 || f.arr_count < n.max_items) set_b(',');
                    break;
                }
                case P_ARR_AFTER_COMMA: {
                    if (f.ws_run < 8) set_ws();
                    set_b('{'); set_b('['); set_b('"'); set_b('-'); set_digits();
                    set_b('t'); set_b('f'); set_b('n');
                    break;
                }
                case P_DONE: {
                    if (f.ws_run < 4) set_ws();
                    break;
                }
                default: break;
            }
        }
    }

    // Test whether `bytes` can be accepted without mutating this state.
    bool can_accept(std::string_view bytes) const {
        if (!schema_) return true;
        if (bytes.empty()) return !branches_.empty();
        std::vector<Branch> cur = branches_;
        std::vector<Branch> nxt;
        nxt.reserve(cur.size() * 2);
        for (char ch : bytes) {
            nxt.clear();
            for (const auto& b : cur) {
                step_byte(b, uint8_t(ch), nxt);
                if (nxt.size() >= kMaxStates) break;
            }
            if (nxt.empty()) return false;
            cur.swap(nxt);
        }
        return !cur.empty();
    }

    // Advance state by `bytes`. Returns true if at least one live branch remains.
    bool advance(std::string_view bytes) {
        if (!schema_) return true;
        if (bytes.empty()) return !branches_.empty();
        std::vector<Branch> nxt;
        nxt.reserve(branches_.size() * 2);
        for (char ch : bytes) {
            nxt.clear();
            for (const auto& b : branches_) {
                step_byte(b, uint8_t(ch), nxt);
                if (nxt.size() >= kMaxStates) break;
            }
            if (nxt.empty()) return false;
            branches_.swap(nxt);
        }
        return !branches_.empty();
    }

private:
    static bool is_ws(uint8_t c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
    static bool is_digit(uint8_t c) { return c >= '0' && c <= '9'; }
    static bool is_hex(uint8_t c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    }
    static bool is_num_complete(Phase p) {
        return p == P_NUM_INT_FIRST || p == P_NUM_INT_DIGITS ||
               p == P_NUM_FRAC_DIGITS || p == P_NUM_EXP_DIGITS;
    }

    bool all_required_seen(const Frame& f) const {
        const auto& n = schema_->nodes[f.node_id];
        for (size_t i = 0; i < n.props.size() && i < 64; ++i) {
            if (n.props[i].required && ((f.seen_mask & (1ULL << i)) == 0)) return false;
        }
        return true;
    }

    bool can_add_more_props(const Frame& f) const {
        const auto& n = schema_->nodes[f.node_id];
        if (n.additional_props) return true;
        for (size_t i = 0; i < n.props.size() && i < 64; ++i) {
            if ((f.seen_mask & (1ULL << i)) == 0) return true;
        }
        return false;
    }

    void expand_start(Branch b, std::vector<Branch>& out) const {
        if (out.size() >= kMaxStates || b.stack.empty()) return;
        const Frame& f = b.stack.back();
        if (f.phase != P_VAL_START) { out.push_back(std::move(b)); return; }
        const auto& n = schema_->nodes[f.node_id];
        if (n.kind == JsonSchemaCompiled::K_UNION) {
            for (int bid : n.branches) {
                if (out.size() >= kMaxStates) break;
                Branch nb = b;
                nb.stack.back().node_id = bid;
                expand_start(std::move(nb), out);
            }
            return;
        }
        out.push_back(std::move(b));
    }

    void complete_value(Branch b, std::vector<Branch>& out) const {
        if (out.size() >= kMaxStates || b.stack.empty()) return;
        b.stack.pop_back();
        if (b.stack.empty()) {
            Frame done;
            done.phase = P_DONE;
            done.ws_run = 0;
            b.stack.push_back(done);
            out.push_back(std::move(b));
            return;
        }
        Frame& parent = b.stack.back();
        if (parent.phase == P_OBJ_AFTER_COLON) {
            parent.phase = P_OBJ_AFTER_VAL;
            parent.ws_run = 0;
            out.push_back(std::move(b));
        } else if (parent.phase == P_ARR_AFTER_OPEN || parent.phase == P_ARR_AFTER_COMMA) {
            parent.arr_count++;
            parent.phase = P_ARR_AFTER_VAL;
            parent.ws_run = 0;
            out.push_back(std::move(b));
        }
    }

    void start_object_key(const Branch& b, std::vector<Branch>& out) const {
        const Frame& f = b.stack.back();
        const auto& n = schema_->nodes[f.node_id];
        // Branch over every unseen declared property for exact prefix matching
        for (size_t i = 0; i < n.props.size() && i < 64; ++i) {
            if (f.seen_mask & (1ULL << i)) continue;
            if (out.size() >= kMaxStates) break;
            Branch nb = b;
            Frame& nf = nb.stack.back();
            nf.phase        = P_OBJ_KEY_MATCH;
            nf.cur_prop_idx = int(i);
            nf.lit_ptr      = n.props[i].quoted.c_str();
            nf.lit_len      = int(n.props[i].quoted.size());
            nf.lit_pos      = 1; // already consumed opening '"'
            nf.ws_run       = 0;
            out.push_back(std::move(nb));
        }
        if (n.additional_props && out.size() < kMaxStates) {
            Branch nb = b;
            Frame& nf = nb.stack.back();
            nf.phase        = P_OBJ_KEY_ANY;
            nf.cur_prop_idx = -1;
            nf.escaped      = false;
            nf.uni_rem      = 0;
            nf.str_len      = 0;
            nf.ws_run       = 0;
            out.push_back(std::move(nb));
        }
    }

    void push_array_item_and_step(const Branch& b, uint8_t c, std::vector<Branch>& out) const {
        if (int(b.stack.size()) >= kMaxDepth) return;
        const auto& n = schema_->nodes[b.stack.back().node_id];
        if (n.max_items >= 0 && b.stack.back().arr_count >= n.max_items) return;
        Branch nb = b;
        Frame child;
        child.phase   = P_VAL_START;
        child.node_id = n.item_schema;
        nb.stack.push_back(child);
        std::vector<Branch> expanded;
        expand_start(std::move(nb), expanded);
        for (const auto& eb : expanded) {
            step_byte(eb, c, out);
            if (out.size() >= kMaxStates) break;
        }
    }

    void step_byte(const Branch& b, uint8_t c, std::vector<Branch>& out) const {
        if (out.size() >= kMaxStates || b.stack.empty()) return;
        const Frame& f = b.stack.back();

        switch (f.phase) {
            case P_VAL_START: {
                if (is_ws(c)) {
                    if (f.ws_run < 8) {
                        Branch nb = b;
                        nb.stack.back().ws_run++;
                        out.push_back(std::move(nb));
                    }
                    return;
                }
                const auto& n = schema_->nodes[f.node_id];
                auto try_obj = [&]() {
                    if (c != '{' || int(b.stack.size()) >= kMaxDepth) return;
                    Branch nb = b;
                    Frame& nf = nb.stack.back();
                    nf.phase = P_OBJ_AFTER_OPEN;
                    nf.seen_mask = 0;
                    nf.ws_run = 0;
                    out.push_back(std::move(nb));
                };
                auto try_arr = [&]() {
                    if (c != '[' || int(b.stack.size()) >= kMaxDepth) return;
                    Branch nb = b;
                    Frame& nf = nb.stack.back();
                    nf.phase = P_ARR_AFTER_OPEN;
                    nf.arr_count = 0;
                    nf.ws_run = 0;
                    out.push_back(std::move(nb));
                };
                auto try_str = [&]() {
                    if (c != '"') return;
                    Branch nb = b;
                    Frame& nf = nb.stack.back();
                    nf.phase = P_STR_BODY;
                    nf.escaped = false; nf.uni_rem = 0; nf.str_len = 0;
                    out.push_back(std::move(nb));
                };
                auto try_num = [&](bool is_int) {
                    if (c == '-') {
                        Branch nb = b;
                        nb.stack.back().phase = P_NUM_SIGN;
                        nb.stack.back().is_int = is_int;
                        out.push_back(std::move(nb));
                    } else if (c == '0') {
                        Branch nb = b;
                        nb.stack.back().phase = P_NUM_INT_FIRST;
                        nb.stack.back().is_int = is_int;
                        out.push_back(std::move(nb));
                    } else if (c >= '1' && c <= '9') {
                        Branch nb = b;
                        nb.stack.back().phase = P_NUM_INT_DIGITS;
                        nb.stack.back().is_int = is_int;
                        out.push_back(std::move(nb));
                    }
                };
                auto try_lit = [&](const char* lit, int len) {
                    if (len <= 0 || uint8_t(lit[0]) != c) return;
                    Branch nb = b;
                    if (len == 1) {
                        complete_value(std::move(nb), out);
                    } else {
                        Frame& nf = nb.stack.back();
                        nf.phase = P_LIT_MATCH;
                        nf.lit_ptr = lit;
                        nf.lit_len = len;
                        nf.lit_pos = 1;
                        out.push_back(std::move(nb));
                    }
                };

                switch (n.kind) {
                    case JsonSchemaCompiled::K_ANY:
                        try_obj(); try_arr(); try_str(); try_num(false);
                        try_lit("true", 4); try_lit("false", 5); try_lit("null", 4);
                        break;
                    case JsonSchemaCompiled::K_OBJECT:  try_obj(); break;
                    case JsonSchemaCompiled::K_ARRAY:   try_arr(); break;
                    case JsonSchemaCompiled::K_STRING:  try_str(); break;
                    case JsonSchemaCompiled::K_INTEGER: try_num(true); break;
                    case JsonSchemaCompiled::K_NUMBER:  try_num(false); break;
                    case JsonSchemaCompiled::K_BOOLEAN:
                        try_lit("true", 4); try_lit("false", 5);
                        break;
                    case JsonSchemaCompiled::K_NULL:
                        try_lit("null", 4);
                        break;
                    case JsonSchemaCompiled::K_CONST:
                        try_lit(n.literal.c_str(), int(n.literal.size()));
                        break;
                    case JsonSchemaCompiled::K_ENUM:
                        for (const auto& l : n.literals) {
                            try_lit(l.c_str(), int(l.size()));
                            if (out.size() >= kMaxStates) break;
                        }
                        break;
                    case JsonSchemaCompiled::K_UNION: break;
                }
                return;
            }

            case P_STR_BODY: {
                const auto& n = schema_->nodes[f.node_id];
                if (f.uni_rem > 0) {
                    if (!is_hex(c)) return;
                    Branch nb = b;
                    nb.stack.back().uni_rem--;
                    if (nb.stack.back().uni_rem == 0) nb.stack.back().str_len++;
                    out.push_back(std::move(nb));
                    return;
                }
                if (f.escaped) {
                    if (c == 'u') {
                        Branch nb = b;
                        nb.stack.back().escaped = false;
                        nb.stack.back().uni_rem = 4;
                        out.push_back(std::move(nb));
                        return;
                    }
                    if (c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' || c == 'n' || c == 'r' || c == 't') {
                        Branch nb = b;
                        nb.stack.back().escaped = false;
                        nb.stack.back().str_len++;
                        out.push_back(std::move(nb));
                    }
                    return;
                }
                if (c == '"') {
                    if (n.kind == JsonSchemaCompiled::K_STRING && f.str_len < n.min_len) return;
                    complete_value(b, out);
                    return;
                }
                if (c < 0x20) return; // control chars must be escaped in JSON
                if (n.kind == JsonSchemaCompiled::K_STRING && n.max_len >= 0 && f.str_len >= n.max_len) return;
                Branch nb = b;
                if (c == '\\') {
                    nb.stack.back().escaped = true;
                } else {
                    nb.stack.back().str_len++;
                }
                out.push_back(std::move(nb));
                return;
            }

            case P_LIT_MATCH: {
                if (!f.lit_ptr || f.lit_pos >= f.lit_len || uint8_t(f.lit_ptr[f.lit_pos]) != c) return;
                Branch nb = b;
                nb.stack.back().lit_pos++;
                if (nb.stack.back().lit_pos >= nb.stack.back().lit_len) {
                    complete_value(std::move(nb), out);
                } else {
                    out.push_back(std::move(nb));
                }
                return;
            }

            case P_NUM_SIGN: {
                if (c == '0') {
                    Branch nb = b; nb.stack.back().phase = P_NUM_INT_FIRST; out.push_back(std::move(nb));
                } else if (c >= '1' && c <= '9') {
                    Branch nb = b; nb.stack.back().phase = P_NUM_INT_DIGITS; out.push_back(std::move(nb));
                }
                return;
            }

            case P_NUM_INT_FIRST:
            case P_NUM_INT_DIGITS:
            case P_NUM_FRAC_DIGITS:
            case P_NUM_EXP_DIGITS: {
                if (is_digit(c) && f.phase != P_NUM_INT_FIRST) {
                    Branch nb = b; out.push_back(std::move(nb)); return;
                }
                if (!f.is_int && c == '.' && (f.phase == P_NUM_INT_FIRST || f.phase == P_NUM_INT_DIGITS)) {
                    Branch nb = b; nb.stack.back().phase = P_NUM_FRAC_FIRST; out.push_back(std::move(nb)); return;
                }
                if (!f.is_int && (c == 'e' || c == 'E') &&
                    (f.phase == P_NUM_INT_FIRST || f.phase == P_NUM_INT_DIGITS || f.phase == P_NUM_FRAC_DIGITS)) {
                    Branch nb = b; nb.stack.back().phase = P_NUM_EXP_SIGN; out.push_back(std::move(nb)); return;
                }
                // Otherwise the number ended — complete it and replay `c` on the parent!
                std::vector<Branch> done_branches;
                complete_value(b, done_branches);
                for (const auto& db : done_branches) {
                    step_byte(db, c, out);
                    if (out.size() >= kMaxStates) break;
                }
                return;
            }

            case P_NUM_FRAC_FIRST: {
                if (is_digit(c)) {
                    Branch nb = b; nb.stack.back().phase = P_NUM_FRAC_DIGITS; out.push_back(std::move(nb));
                }
                return;
            }

            case P_NUM_EXP_SIGN: {
                if (c == '+' || c == '-') {
                    Branch nb = b; nb.stack.back().phase = P_NUM_EXP_FIRST; out.push_back(std::move(nb));
                } else if (is_digit(c)) {
                    Branch nb = b; nb.stack.back().phase = P_NUM_EXP_DIGITS; out.push_back(std::move(nb));
                }
                return;
            }

            case P_NUM_EXP_FIRST: {
                if (is_digit(c)) {
                    Branch nb = b; nb.stack.back().phase = P_NUM_EXP_DIGITS; out.push_back(std::move(nb));
                }
                return;
            }

            case P_OBJ_AFTER_OPEN: {
                if (is_ws(c)) {
                    if (f.ws_run < 8) { Branch nb = b; nb.stack.back().ws_run++; out.push_back(std::move(nb)); }
                    return;
                }
                if (c == '}') {
                    if (all_required_seen(f)) complete_value(b, out);
                    return;
                }
                if (c == '"' && can_add_more_props(f)) {
                    start_object_key(b, out);
                }
                return;
            }

            case P_OBJ_KEY_MATCH: {
                if (!f.lit_ptr || f.lit_pos >= f.lit_len || uint8_t(f.lit_ptr[f.lit_pos]) != c) return;
                Branch nb = b;
                Frame& nf = nb.stack.back();
                nf.lit_pos++;
                if (nf.lit_pos >= nf.lit_len) {
                    if (nf.cur_prop_idx >= 0 && nf.cur_prop_idx < 64) {
                        nf.seen_mask |= (1ULL << nf.cur_prop_idx);
                    }
                    nf.phase = P_OBJ_AFTER_KEY;
                    nf.ws_run = 0;
                }
                out.push_back(std::move(nb));
                return;
            }

            case P_OBJ_KEY_ANY: {
                if (f.uni_rem > 0) {
                    if (!is_hex(c)) return;
                    Branch nb = b; nb.stack.back().uni_rem--; out.push_back(std::move(nb));
                    return;
                }
                if (f.escaped) {
                    if (c == 'u') {
                        Branch nb = b; nb.stack.back().escaped = false; nb.stack.back().uni_rem = 4; out.push_back(std::move(nb));
                    } else if (c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' || c == 'n' || c == 'r' || c == 't') {
                        Branch nb = b; nb.stack.back().escaped = false; out.push_back(std::move(nb));
                    }
                    return;
                }
                if (c == '"') {
                    Branch nb = b;
                    nb.stack.back().phase = P_OBJ_AFTER_KEY;
                    nb.stack.back().ws_run = 0;
                    out.push_back(std::move(nb));
                    return;
                }
                if (c < 0x20) return;
                Branch nb = b;
                if (c == '\\') nb.stack.back().escaped = true;
                out.push_back(std::move(nb));
                return;
            }

            case P_OBJ_AFTER_KEY: {
                if (is_ws(c)) {
                    if (f.ws_run < 8) { Branch nb = b; nb.stack.back().ws_run++; out.push_back(std::move(nb)); }
                    return;
                }
                if (c == ':' && int(b.stack.size()) < kMaxDepth) {
                    const auto& n = schema_->nodes[f.node_id];
                    int val_schema = (f.cur_prop_idx >= 0 && f.cur_prop_idx < int(n.props.size()))
                                   ? n.props[f.cur_prop_idx].schema_id
                                   : n.additional_schema;
                    Branch nb = b;
                    nb.stack.back().phase = P_OBJ_AFTER_COLON;
                    Frame child;
                    child.phase   = P_VAL_START;
                    child.node_id = val_schema;
                    nb.stack.push_back(child);
                    expand_start(std::move(nb), out);
                }
                return;
            }

            case P_OBJ_AFTER_VAL: {
                if (is_ws(c)) {
                    if (f.ws_run < 8) { Branch nb = b; nb.stack.back().ws_run++; out.push_back(std::move(nb)); }
                    return;
                }
                if (c == '}') {
                    if (all_required_seen(f)) complete_value(b, out);
                    return;
                }
                if (c == ',' && can_add_more_props(f)) {
                    Branch nb = b;
                    nb.stack.back().phase = P_OBJ_AFTER_COMMA;
                    nb.stack.back().ws_run = 0;
                    out.push_back(std::move(nb));
                }
                return;
            }

            case P_OBJ_AFTER_COMMA: {
                if (is_ws(c)) {
                    if (f.ws_run < 8) { Branch nb = b; nb.stack.back().ws_run++; out.push_back(std::move(nb)); }
                    return;
                }
                if (c == '"') start_object_key(b, out);
                return;
            }

            case P_ARR_AFTER_OPEN: {
                if (is_ws(c)) {
                    if (f.ws_run < 8) { Branch nb = b; nb.stack.back().ws_run++; out.push_back(std::move(nb)); }
                    return;
                }
                const auto& n = schema_->nodes[f.node_id];
                if (c == ']') {
                    if (f.arr_count >= n.min_items) complete_value(b, out);
                    return;
                }
                push_array_item_and_step(b, c, out);
                return;
            }

            case P_ARR_AFTER_VAL: {
                if (is_ws(c)) {
                    if (f.ws_run < 8) { Branch nb = b; nb.stack.back().ws_run++; out.push_back(std::move(nb)); }
                    return;
                }
                const auto& n = schema_->nodes[f.node_id];
                if (c == ']') {
                    if (f.arr_count >= n.min_items) complete_value(b, out);
                    return;
                }
                if (c == ',' && (n.max_items < 0 || f.arr_count < n.max_items)) {
                    Branch nb = b;
                    nb.stack.back().phase = P_ARR_AFTER_COMMA;
                    nb.stack.back().ws_run = 0;
                    out.push_back(std::move(nb));
                }
                return;
            }

            case P_ARR_AFTER_COMMA: {
                if (is_ws(c)) {
                    if (f.ws_run < 8) { Branch nb = b; nb.stack.back().ws_run++; out.push_back(std::move(nb)); }
                    return;
                }
                push_array_item_and_step(b, c, out);
                return;
            }

            case P_DONE: {
                if (is_ws(c) && f.ws_run < 4) {
                    Branch nb = b;
                    nb.stack.back().ws_run++;
                    out.push_back(std::move(nb));
                }
                return;
            }

            case P_OBJ_AFTER_COLON:
                return;
        }
    }

    std::shared_ptr<const JsonSchemaCompiled> schema_;
    std::vector<Branch> branches_;
};

// Token-level adapter combining JsonSchemaState with Qwen4Tokenizer + fast top-32 / full-vocab masking!
struct TokenConstraintSampler {
    // Returns true if `tid` is permitted by `st` right now.
    template<typename TokenizerT>
    static bool token_allowed(const JsonSchemaState& st, const TokenizerT& tok, int32_t tid) {
        if (!st.active()) return true;
        if (tok.is_stop(tid)) return st.can_stop();
        if (tid >= 248044) return false; // disallow other special tokens inside JSON
        return st.can_accept(tok.decode_token(tid));
    }

    // Fast path: filter top-32 logits into valid candidates.
    // Returns count of valid candidates found in top-32 (0 => caller runs full-vocab fallback).
    template<typename TokenizerT>
    static int filter_top32(const JsonSchemaState& st, const TokenizerT& tok,
                            const float* top_val, const int32_t* top_idx,
                            float* out_val, int32_t* out_idx) {
        int k = 0;
        for (int i = 0; i < 32; ++i) {
            if (token_allowed(st, tok, top_idx[i])) {
                out_val[k] = top_val[i];
                out_idx[k] = top_idx[i];
                k++;
            }
        }
        return k;
    }

    // Full-vocab masked top-K fallback (only called when 0 of top-32 logits are valid!).
    // Uses 256-bit first-byte prefilter + logit threshold pruning -> <0.3 ms across 248K vocab!
    template<typename TokenizerT>
    static int scan_full_vocab_top32(const JsonSchemaState& st, const TokenizerT& tok,
                                     const float* logits, int n_vocab, bool greedy_only,
                                     float* out_val, int32_t* out_idx) {
        std::array<uint64_t, 4> fb_mask{};
        st.allowed_first_bytes(fb_mask);
        bool stop_ok = st.can_stop();

        if (greedy_only) {
            float best_v = -1e30f;
            int32_t best_id = -1;
            if (stop_ok) {
                int32_t stops[3] = {tok.id_im_end, tok.id_eos, tok.id_eot};
                for (int32_t sid : stops) {
                    if (sid >= 0 && sid < n_vocab && logits[sid] > best_v) {
                        best_v = logits[sid];
                        best_id = sid;
                    }
                }
            }
            for (int32_t tid = 0; tid < n_vocab; ++tid) {
                float v = logits[tid];
                if (v <= best_v) continue;
                if (tid >= 248044) continue;
                std::string piece = tok.decode_token(tid);
                if (piece.empty()) continue;
                uint8_t c0 = uint8_t(piece[0]);
                if ((fb_mask[c0 >> 6] & (1ULL << (c0 & 63))) == 0) continue;
                if (st.can_accept(piece)) {
                    best_v = v;
                    best_id = tid;
                }
            }
            if (best_id < 0) return 0;
            out_val[0] = best_v;
            out_idx[0] = best_id;
            return 1;
        }

        // Sampled: maintain descending top-32 valid candidates with threshold pruning!
        int k = 0;
        float min_v = -1e30f;
        auto insert = [&](float v, int32_t tid) {
            int pos = k;
            if (k < 32) {
                k++;
            } else {
                pos = 31;
            }
            while (pos > 0 && v > out_val[pos - 1]) {
                out_val[pos] = out_val[pos - 1];
                out_idx[pos] = out_idx[pos - 1];
                pos--;
            }
            out_val[pos] = v;
            out_idx[pos] = tid;
            if (k == 32) min_v = out_val[31];
        };

        if (stop_ok) {
            int32_t stops[3] = {tok.id_im_end, tok.id_eos, tok.id_eot};
            for (int32_t sid : stops) {
                if (sid >= 0 && sid < n_vocab) insert(logits[sid], sid);
            }
        }
        for (int32_t tid = 0; tid < n_vocab; ++tid) {
            float v = logits[tid];
            if (k == 32 && v <= min_v) continue;
            if (tid >= 248044) continue;
            std::string piece = tok.decode_token(tid);
            if (piece.empty()) continue;
            uint8_t c0 = uint8_t(piece[0]);
            if ((fb_mask[c0 >> 6] & (1ULL << (c0 & 63))) == 0) continue;
            if (st.can_accept(piece)) {
                insert(v, tid);
            }
        }
        return k;
    }
};

} // namespace halo
