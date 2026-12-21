#pragma once

#include "nc_engine.hpp"
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

namespace strata::nemochonk {

// Two HTTP workers share one engine. Every engine access is serialized,
// including selection of the active sequence and writes to the prefix cache.
// The second arrival executes a combined pass while its partner sleeps.
struct NanoSlots {
    NcEngine& engine;
    std::mutex mutex;
    std::condition_variable ready;
    bool busy[2]{};
    bool decoding[2]{};
    std::vector<int> prompts[2];
    struct Pending {
        NcEngine::Job job;
        bool done = false;
        bool ok = false;
        std::string error;
    };
    Pending* waiting[2]{};
    uint64_t paired_steps = 0;

    explicit NanoSlots(NcEngine& eng) : engine(eng) {}

    struct Request {
        NanoSlots& pool;
        std::unique_lock<std::mutex> lock;
        int slot;

        Request(NanoSlots& p, const std::vector<int>& prompt, int n)
            : pool(p), lock(p.mutex), slot(0) {
            // Prefer a matching conversation when both slots are idle.
            auto match = [&](int i) {
                const auto& prev = pool.prompts[i];
                return std::mismatch(prompt.begin(), prompt.end(), prev.begin(), prev.end()).first - prompt.begin();
            };
            if (pool.busy[0] || (n == 2 && !pool.busy[1] && match(1) > match(0))) slot = 1;
            pool.busy[slot] = true;
            pool.prompts[slot] = prompt;
            pool.ready.notify_all();
            // Let a short tool call finish before splitting a file read into
            // 64-token slices. A long stream still gets interleaved prefill.
            if (n == 2 && pool.decoding[1-slot]) {
                pool.ready.wait_for(lock, std::chrono::milliseconds(600),
                                    [&]{ return !pool.decoding[1-slot]; });
            }
            // Include short initial prompts so both agents can start together.
            if (n == 2 && !pool.busy[1-slot]) {
                pool.ready.wait_for(lock, std::chrono::milliseconds(25),
                                    [&]{ return pool.busy[1-slot]; });
            }
            pool.engine.select_slot(slot);
        }

        ~Request() {
            if (!lock.owns_lock()) lock.lock();
            pool.busy[slot] = pool.decoding[slot] = false;
            pool.ready.notify_all();
        }

        void resume() {
            lock.lock();
            pool.engine.select_slot(slot);
        }

        bool run(NcEngine::Job job, std::string& err) {
            auto& eng = pool.engine;
            const int other = 1-slot;
            if (pool.busy[other]) {
                auto* peer = pool.waiting[other];
                if (peer && peer->job.count + job.count <= eng.max_chunk()) {
                    pool.waiting[other] = nullptr;
                    peer->ok = slot == 0 ? eng.forward_pair(job, peer->job, err)
                                         : eng.forward_pair(peer->job, job, err);
                    peer->error = err;
                    peer->done = true;
                    ++pool.paired_steps;
                    eng.select_slot(slot);
                    pool.ready.notify_all();
                    return peer->ok;
                }
                if (!peer) {
                    Pending mine{job};
                    pool.waiting[slot] = &mine;
                    pool.ready.wait_for(lock, std::chrono::milliseconds(1),
                                        [&]{ return mine.done || !pool.busy[other]; });
                    pool.waiting[slot] = nullptr;
                    eng.select_slot(slot);
                    if (mine.done) {
                        err = mine.error;
                        return mine.ok;
                    }
                }
            }
            const auto& p = job.sampling;
            if (job.result) return eng.forward_and_sample(job.ids, job.count, p.temp, p.top_p,
                                                         p.min_p, p.top_k, job.seed, job.result, err);
            return eng.forward_tokens(job.ids, job.count, false, nullptr, nullptr, err);
        }

        bool prefill(const int* ids, int n, NcSamplingParams sampling, uint64_t seed,
                     int* result, std::string& err) {
            while (n > 0) {
                const int chunk = pool.engine.max_chunk();
                int limit = pool.busy[1-slot] ? chunk / 2 : chunk;
                // Bound interference with a request that is already streaming.
                if (pool.decoding[1-slot]) limit = std::min(limit, 64);
                const int count = std::min(n, limit);
                if (!run({ids, count, sampling, seed, count == n ? result : nullptr}, err)) return false;
                ids += count;
                n -= count;
                if (n) {
                    lock.unlock();
                    std::this_thread::yield();
                    resume();
                }
            }
            return true;
        }
    };
};

} // namespace strata::nemochonk
