// SPDX-License-Identifier: MIT
#pragma once

#include "ink_backend.h"
#include "ink_disk_session_io.hpp"
#include "ink_pic_reuse.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <vector>

namespace ink2 {

// The backend format is private to Inkling. Keep a single exact prompt checkpoint for this model profile.
class DiskPromptCache {
public:
    DiskPromptCache(const std::string& model, InkBackend& backend) : backend_(backend) {
        const char* directory = std::getenv("STRATA_INK_CONVERSATION_CACHE_DIR");
        if (!directory || !*directory || !backend_.disk_prompt_bytes(1)) return;
        auto model_path = std::filesystem::u8path(model);
        std::error_code ec;
        auto size = std::filesystem::file_size(model_path, ec);
        if (ec) return;
        auto stamp = std::filesystem::last_write_time(model_path, ec).time_since_epoch().count();
        if (ec) return;
        key_ = 14695981039346656037ull;
        for (unsigned char byte : model) key_ = (key_ ^ byte) * 1099511628211ull;
        key_ ^= static_cast<uint64_t>(stamp) ^ (static_cast<uint64_t>(size) * 1099511628211ull);
        auto root = std::filesystem::u8path(directory);
        std::filesystem::create_directories(root, ec);
        if (!ec) path_ = root / "prompt.inkc";
    }

    int restore(const std::vector<int32_t>& prompt) {
        if (path_.empty()) return 0;
        std::error_code ec;
        const auto file_bytes = std::filesystem::file_size(path_, ec);
        if (ec || file_bytes > kLimit) return 0;
        std::fstream file(path_, std::ios::binary | std::ios::in);
        DiskSessionIo io(file, true);
        Header header{};
        if (!io.block(&header, sizeof(header)) || header.magic != kMagic || header.model != key_ ||
            header.tokens < kMinTokens || header.tokens >= prompt.size()) return 0;
        const int pos = static_cast<int>(header.tokens);
        const uint64_t payload = backend_.disk_prompt_bytes(pos);
        if (!payload || file_bytes != size_for(pos, payload)) return 0;
        std::vector<int32_t> prefix(pos);
        if (!io.block(prefix.data(), prefix.size() * sizeof(int32_t)) ||
            !std::equal(prefix.begin(), prefix.end(), prompt.begin())) return 0;
        if (!backend_.disk_prompt_transfer(pos, io)) {
            std::fprintf(stderr, "[Inkling] ignoring unreadable disk prompt cache; replaying the prompt\n");
            return 0;
        }
        std::fprintf(stderr, "[Inkling] restored %d prompt tokens from disk\n", pos);
        return pos;
    }

    void save(std::vector<int32_t>& prefix, const std::vector<PicSpan>& pictures) {
        if (path_.empty() || prefix.size() < kMinTokens) return;
        const int pos = static_cast<int>(prefix.size());
        if (!pics_match(pictures, pos, {})) return;  // only token IDs are stored in this format
        const uint64_t payload = backend_.disk_prompt_bytes(pos);
        const uint64_t total = size_for(pos, payload);
        if (!payload || total > kLimit) return;
        std::error_code ec;
        const auto space = std::filesystem::space(path_.parent_path(), ec);
        if (ec || space.available < total + (1ull << 30)) return;
        auto temporary = path_;
        temporary += ".tmp";
        std::fstream file(temporary, std::ios::binary | std::ios::out | std::ios::trunc);
        DiskSessionIo io(file, false);
        Header header{kMagic, key_, static_cast<uint64_t>(pos)};
        const bool written = io.block(&header, sizeof(header)) &&
                             io.block(prefix.data(), prefix.size() * sizeof(int32_t)) &&
                             backend_.disk_prompt_transfer(pos, io);
        file.close();
        if (written && file) {
            std::filesystem::rename(temporary, path_, ec);
            if (!ec) {
                std::fprintf(stderr, "[Inkling] saved %d prompt tokens to disk\n", pos);
                return;
            }
        }
        std::filesystem::remove(temporary, ec);
        std::fprintf(stderr, "[Inkling] could not publish the disk prompt cache\n");
    }

private:
    struct Header {
        uint64_t magic;
        uint64_t model;
        uint64_t tokens;
    };
    static constexpr uint64_t kMagic = 0x324353444b4e49ull;   // v1 may contain picture embeddings behind ordinary token IDs
    static constexpr uint64_t kMinTokens = 1024;
    static constexpr uint64_t kLimit = 3ull << 30;
    static uint64_t size_for(int pos, uint64_t payload) {
        return sizeof(Header) + static_cast<uint64_t>(pos) * sizeof(int32_t) + payload + sizeof(uint64_t);
    }

    InkBackend& backend_;
    std::filesystem::path path_;
    uint64_t key_ = 0;
};

}  // namespace ink2
