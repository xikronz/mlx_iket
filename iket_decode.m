#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <dlfcn.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>

// Reads an Xcode GPU replay (.gpuprofiler_raw) through Xcode's private shader-profiler framework. Writes:
//   trace.json     replay facts and record layouts
//   cliques.bin    every SIMD group: core, times, entry PC, threadgroup position, simdgroup index
//   groups.jsonl   sampled groups: spans, per-instruction retire and blocked time, retirement lane, stall sites
//   labels.json    span labels
//   binaries.json  instruction facts and debug tables
//   counters.json  GPU-wide counter series
// --windows adds the raw instruction trace (windows.bin, patterns.json).
// --events GEN:VARIANT:REVISION:PULSE:ERA:COUNT times groups from the raw per-core trace (see "raw trace events").

@interface NSObject (IKETReader)
+ (id)dataFromArchivedDataURL:(NSURL *)url;
+ (id)shared;
- (instancetype)initWithStreamData:(id)stream llvmHelperPath:(NSString *)path;
- (void)processStreamData;
- (void)waitUntilFinished;
- (id)mioData;
- (NSArray *)uscs;
- (uint64_t)cliquesCount;
- (const uint8_t *)cliqueFromCliqueIndex:(const uint32_t *)index;
- (const uint8_t *)computePositions;
- (uint64_t)computePositionCount;
- (uint64_t)firstPCForCliqueAtIndex:(uint32_t)index;
- (uint64_t)timestampBegin;
- (uint64_t)timestampEnd;
- (uint64_t)gpuTime;
- (BOOL)consistentStateAchieved;
- (uint32_t)profiledState;
- (instancetype)initWithTraceData:(id)trace style:(uint32_t)style options:(uint32_t)options delegate:(id)delegate;
- (BOOL)generateCliqueIndex:(uint32_t)clique uscIndex:(uint32_t)usc;
- (id)nodeForStyle:(uint32_t)style;
- (NSArray *)children;
- (uint32_t)timestampCount;
- (const uint64_t *)startTimestamps;
- (const uint64_t *)endTimestamps;
- (const uint32_t *)location;
- (BOOL)inlined;
- (BOOL)synthesized;
- (NSString *)debugFunctionName;
- (NSString *)debugFilePath;
- (uint32_t)instructionBegin;
- (uint32_t)instructionEnd;
- (uint32_t)loopCount;
- (uint64_t)index;
- (uint64_t)addressForInstructionAtIndex:(uint32_t)index;
- (uint32_t)binaryRangeIndexForInstructionIndex:(uint32_t)index;
- (const uint32_t *)debugLocations;
- (uint64_t)debugLocationCount;
- (const uint8_t *)debugBinaryRanges;
- (uint64_t)debugBinaryRangeCount;
- (uint64_t)instructionInfoCount;
- (const uint8_t *)instructionInfo;
- (id)timelineCounters;
- (id)counters;
- (const double *)values;
- (const uint64_t *)timestamps;
- (uint64_t)sampleCount;
- (id)debugFilePathForDebugLocationAtIndex:(uint32_t)index;
- (id)debugFunctionNameForDebugLocationAtIndex:(uint32_t)index;
@end

typedef struct { uint16_t field[6]; } AcceleratorFacts;
@interface NSObject (IKETAccelerator)
- (AcceleratorFacts)getNeuralAcceleratorMetadata:(uint32_t)index;
@end

static const uint32_t NONE = UINT32_MAX;

static int fail(NSString *message) {
    fprintf(stderr, "%s\n", message.UTF8String);
    return 1;
}

static void *grow(void *items, size_t *capacity, size_t size) {
    *capacity = *capacity ? *capacity * 2 : 4096;
    void *bigger = realloc(items, *capacity * size);
    if (!bigger) { fprintf(stderr, "out of memory\n"); exit(1); }
    return bigger;
}

// ---- instruction-trace tap: a subclass of Xcode's history builder that records each callback

typedef struct { uint64_t ts, next; uint32_t count, firstRun; } Packet;
typedef struct { uint32_t start, length, hits, binary; } Run;

static Packet *packets; static size_t packetCount, packetCapacity;
static Run *runs; static size_t runCount, runCapacity;
static NSMutableDictionary<NSNumber *, id> *binaryObjects;

#define SUPER(self) struct objc_super parent = { self, class_getSuperclass(object_getClass(self)) }

static void tapTimestamp(id self, SEL _cmd, uint64_t ts, uint64_t next, uint32_t count) {
    if (packetCount == packetCapacity) packets = grow(packets, &packetCapacity, sizeof(Packet));
    packets[packetCount++] = (Packet){ ts, next, count, (uint32_t)runCount };
    SUPER(self);
    ((void (*)(struct objc_super *, SEL, uint64_t, uint64_t, uint32_t))objc_msgSendSuper)(&parent, _cmd, ts, next, count);
}

static void tapInstruction(id self, SEL _cmd, uint32_t instruction, void *range, id binary, uint32_t hits) {
    uint32_t binaryIndex = (uint32_t)[binary index];
    BOOL sameWindow = packetCount && runCount > packets[packetCount - 1].firstRun;
    Run *last = runCount ? &runs[runCount - 1] : NULL;
    if (sameWindow && last->binary == binaryIndex && last->hits == hits && last->start + last->length == instruction) {
        last->length++;
    } else {
        if (!last || last->binary != binaryIndex) {
            NSNumber *key = @(binaryIndex);
            if (!binaryObjects[key]) binaryObjects[key] = binary;
        }
        if (runCount == runCapacity) runs = grow(runs, &runCapacity, sizeof(Run));
        runs[runCount++] = (Run){ instruction, 1, hits, binaryIndex };
    }
    SUPER(self);
    ((void (*)(struct objc_super *, SEL, uint32_t, void *, id, uint32_t))objc_msgSendSuper)(&parent, _cmd, instruction, range, binary, hits);
}

static Class tappedHistoryClass(Class base) {
    Class tapped = objc_allocateClassPair(base, "IKETTappedHistory", 0);
    struct { const char *name; IMP imp; } taps[] = {
        { "timestamp:next:instructionCount:", (IMP)tapTimestamp },
        { "processInstruction:binaryRange:binary:numHits:", (IMP)tapInstruction },
    };
    for (size_t i = 0; i < sizeof taps / sizeof *taps; i++) {
        Method method = class_getInstanceMethod(base, sel_registerName(taps[i].name));
        if (!method || !class_addMethod(tapped, sel_registerName(taps[i].name), taps[i].imp, method_getTypeEncoding(method))) return Nil;
    }
    // Refuse an Xcode build whose callback signatures differ.
    const char *ts = method_getTypeEncoding(class_getInstanceMethod(base, sel_registerName(taps[0].name)));
    const char *ins = method_getTypeEncoding(class_getInstanceMethod(base, sel_registerName(taps[1].name)));
    if (strncmp(ts, "v36@0:8Q16Q24I32", 16) || strncmp(ins, "v40@0:8I16^", 11) || !strstr(ins, "@28I36")) return Nil;
    objc_registerClassPair(tapped);
    return tapped;
}

// ---- raw trace events
// Xcode's history draws the instructions that follow a stall at the start of the stall. The raw per-core trace
// (Profiling_f_N.raw), read with the agxps parser in the same framework, has every advance of a group's program
// counter with the pulse it was reported in and a reason. A group's events are a stream of 2-bit codes:
// 0 advance (instruction count, reason), 1 thread-mask change, 2 timestamp (pulse index << 32 | sync index).
// A reason-0 advance right after a timestamp is the pulse heartbeat: its instructions retired in the pulse before.
// Every other advance happened in the pulse after its timestamp. Reasons 2..9 deactivate the group.

typedef struct {
    uint64_t gpu; uint32_t pulse, era, count, pad; uint64_t chunk; int32_t uarch, exclude; uint64_t minTime, maxTime;
    void *filter; uint64_t filterSize; void *sync; uint64_t syncSize; uint32_t maxErrors, pad2; uint64_t timebase, spare[6];
} ParserSetup;
typedef uint64_t (*ArrayGetter)(void *, void *, uint64_t, uint64_t);
typedef uint64_t (*TraceCount)(void *, uint64_t);
typedef uint64_t (*TraceGetter)(void *, uint64_t, void *, uint64_t, uint64_t);
enum { REASONS = 16, GROUP_START = 254, NO_REASON = 255 };  // GROUP_START: nothing came before

static struct {
    BOOL wanted; NSString *problem, *directory;
    uint32_t gen, variant, revision, pulse, era, count;
    uint64_t gpu;
    uint64_t (*gpuCreate)(uint32_t, uint32_t, uint32_t, uint32_t);
    ParserSetup (*setup)(void);
    void *(*parserCreate)(const ParserSetup *);
    void (*parserDestroy)(void *);
    void *(*parse)(void *, const void *, uint64_t, int, int *);
    void (*dataDestroy)(void *);
    uint64_t (*cliqueCount)(void *), (*pulseCountOf)(void *), (*syncCountOf)(void *);
    ArrayGetter cliqueStart, cliqueEnd, cliqueTrace, pulses, syncs;
    TraceCount advanceCount, stampCount, eventCount, entryCount;
    TraceGetter advances, reasons, stamps, events, entries;
    const char *(*reasonName)(uint32_t);
    // the core being read
    uint32_t core, groupCount; BOOL coreOK; void *parser, *data; NSData *file;
    uint64_t *pulseTimes, pulseCount, *traces, *starts, *ends, cliques; uint32_t *rawOf;
} raw = { .core = NONE };

static BOOL rawSymbols(void *library) {
    struct { void *slot; const char *name; } needed[] = {
        { &raw.gpuCreate, "agxps_gpu_create" }, { &raw.setup, "agxps_aps_descriptor_create" },
        { &raw.parserCreate, "agxps_aps_parser_create" }, { &raw.parserDestroy, "agxps_aps_parser_destroy" },
        { &raw.parse, "agxps_aps_parser_parse" }, { &raw.dataDestroy, "agxps_aps_profile_data_destroy" },
        { &raw.cliqueCount, "agxps_aps_profile_data_get_work_cliques_num" },
        { &raw.pulseCountOf, "agxps_aps_profile_data_get_usc_timestamps_num" },
        { &raw.cliqueStart, "agxps_aps_profile_data_get_work_clique_start" },
        { &raw.cliqueEnd, "agxps_aps_profile_data_get_work_clique_end" },
        { &raw.cliqueTrace, "agxps_aps_profile_data_get_work_clique_instruction_trace" },
        { &raw.pulses, "agxps_aps_profile_data_get_usc_timestamps" },
        { &raw.syncCountOf, "agxps_aps_profile_data_get_system_timestamps_num" },
        { &raw.syncs, "agxps_aps_profile_data_get_system_timestamps" },
        { &raw.entryCount, "agxps_aps_clique_instruction_trace_get_init_pcs_num" },
        { &raw.entries, "agxps_aps_clique_instruction_trace_get_init_pcs" },
        { &raw.advanceCount, "agxps_aps_clique_instruction_trace_get_pc_advances_num" },
        { &raw.stampCount, "agxps_aps_clique_instruction_trace_get_timestamp_references_num" },
        { &raw.eventCount, "agxps_aps_clique_instruction_trace_get_execution_events_num" },
        { &raw.advances, "agxps_aps_clique_instruction_trace_get_pc_advances" },
        { &raw.reasons, "agxps_aps_clique_instruction_trace_get_pc_advance_reasons" },
        { &raw.stamps, "agxps_aps_clique_instruction_trace_get_timestamp_references" },
        { &raw.events, "agxps_aps_clique_instruction_trace_get_execution_events" },
        { &raw.reasonName, "agxps_aps_clique_advance_reason_get_string" },
    };
    for (size_t i = 0; i < sizeof needed / sizeof *needed; i++) {
        void *symbol = dlsym(library, needed[i].name);
        if (!symbol) { raw.problem = [NSString stringWithFormat:@"this Xcode build does not export %s", needed[i].name]; return NO; }
        memcpy(needed[i].slot, &symbol, sizeof symbol);
    }
    raw.gpu = raw.gpuCreate(raw.gen, raw.variant, raw.revision, 0);
    return YES;
}

static void unloadCore(void) {
    if (raw.data) raw.dataDestroy(raw.data);
    if (raw.parser) raw.parserDestroy(raw.parser);
    free(raw.pulseTimes); free(raw.traces); free(raw.starts); free(raw.ends); free(raw.rawOf);
    raw.data = raw.parser = NULL; raw.file = nil;
    raw.pulseTimes = raw.traces = raw.starts = raw.ends = NULL; raw.rawOf = NULL;
    raw.core = NONE; raw.coreOK = NO;
}

static uint64_t rawInstructions(uint64_t trace) {
    uint64_t count = raw.advanceCount(raw.data, trace), total = 0;
    uint16_t *advances = malloc((count + 1) * sizeof(uint16_t));
    raw.advances(raw.data, trace, advances, 0, count);
    for (uint64_t i = 0; i < count; i++) total += advances[i];
    free(advances);
    return total;
}

typedef struct { uint64_t begin, end, pc; uint32_t core, group, instructions, position, dispatch, encoder; BOOL ok; } GroupFacts;

static BOOL coreFailed(NSString *why) {  // keeps the first core's reason
    if (!raw.problem) raw.problem = [NSString stringWithFormat:@"core %u: %@", raw.core, why];
    return NO;
}

// Parse one core's raw trace and pair its groups with Xcode's. Xcode lists fewer groups than the trace has (it
// hides some shaders) but keeps the trace's order: pair the groups of each shader entry address in order when
// both sides have as many, with equal instruction counts. Then check the start times against the trace's
// system-time sync points, which keep running when the GPU clock stops.
static BOOL loadCore(uint32_t core, const GroupFacts *groups, uint32_t groupCount) {
    if (raw.core == core) return raw.coreOK;
    unloadCore();
    raw.core = core; raw.groupCount = groupCount;
    NSString *path = [raw.directory stringByAppendingPathComponent:[NSString stringWithFormat:@"Profiling_f_%u.raw", core]];
    raw.file = [NSData dataWithContentsOfFile:path options:NSDataReadingMappedIfSafe error:NULL];
    if (!raw.file.length) return coreFailed(@"its raw trace file is missing");
    ParserSetup setup = raw.setup();
    setup.gpu = raw.gpu; setup.pulse = raw.pulse; setup.era = raw.era; setup.count = raw.count;
    raw.parser = raw.parserCreate(&setup);
    int error = 0;
    raw.data = raw.parser ? raw.parse(raw.parser, raw.file.bytes, raw.file.length, 1, &error) : NULL;
    if (!raw.data || error) return coreFailed(@"the parser rejected its raw trace");
    raw.cliques = raw.cliqueCount(raw.data);
    raw.pulseCount = raw.pulseCountOf(raw.data);
    uint64_t syncCount = raw.syncCountOf(raw.data);
    if (!raw.cliques || !raw.pulseCount || raw.cliques > UINT32_MAX) return coreFailed(@"its raw trace has no groups");
    raw.starts = calloc(raw.cliques, 8); raw.ends = calloc(raw.cliques, 8); raw.traces = calloc(raw.cliques, 8);
    raw.pulseTimes = calloc(raw.pulseCount, 8);
    raw.rawOf = malloc((groupCount + 1) * sizeof(uint32_t));
    raw.cliqueStart(raw.data, raw.starts, 0, raw.cliques);
    raw.cliqueEnd(raw.data, raw.ends, 0, raw.cliques);
    raw.cliqueTrace(raw.data, raw.traces, 0, raw.cliques);
    raw.pulses(raw.data, raw.pulseTimes, 0, raw.pulseCount);

    NSMutableDictionary<NSNumber *, NSMutableArray<NSNumber *> *> *rawByEntry = [NSMutableDictionary dictionary];
    NSMutableDictionary<NSNumber *, NSMutableArray<NSNumber *> *> *groupsByEntry = [NSMutableDictionary dictionary];
    for (uint64_t r = 0; r < raw.cliques; r++) {
        uint64_t entry = 0;
        if ((raw.starts[r] >> 32) >= raw.pulseCount || (raw.ends[r] >> 32) >= raw.pulseCount) continue;
        if (!raw.entryCount(raw.data, raw.traces[r]) || !raw.entries(raw.data, raw.traces[r], &entry, 0, 1)) continue;
        if (!rawByEntry[@(entry)]) rawByEntry[@(entry)] = [NSMutableArray array];
        [rawByEntry[@(entry)] addObject:@(r)];
    }
    for (uint32_t g = 0; g < groupCount; g++) {
        raw.rawOf[g] = NONE;
        if (!groups[g].ok || !groups[g].instructions) continue;
        if (!groupsByEntry[@(groups[g].pc)]) groupsByEntry[@(groups[g].pc)] = [NSMutableArray array];
        [groupsByEntry[@(groups[g].pc)] addObject:@(g)];
    }
    uint64_t paired = 0;
    for (NSNumber *entry in groupsByEntry) {
        NSArray<NSNumber *> *mine = groupsByEntry[entry], *theirs = rawByEntry[entry];
        if (mine.count != theirs.count) continue;
        BOOL same = YES;
        for (NSUInteger i = 0; same && i < mine.count; i++) {
            same = groups[mine[i].unsignedIntValue].instructions == rawInstructions(raw.traces[theirs[i].unsignedLongLongValue]);
        }
        if (!same) continue;
        for (NSUInteger i = 0; i < mine.count; i++) raw.rawOf[mine[i].unsignedIntValue] = theirs[i].unsignedIntValue;
        paired += mine.count;
    }
    if (!paired) return coreFailed(@"no group pairs with a raw group by entry address and instruction count");

    uint64_t *syncTimes = calloc(syncCount + 1, 8);
    raw.syncs(raw.data, syncTimes, 0, syncCount);
    uint32_t earliest = NONE, latest = NONE;
    uint64_t low = UINT64_MAX, high = 0;
    BOOL ok = YES;
    for (uint32_t g = 0; ok && g < groupCount; g++) {
        if (raw.rawOf[g] == NONE) continue;
        uint64_t index = raw.starts[raw.rawOf[g]] & UINT32_MAX;
        ok = index < syncCount;
        if (ok && syncTimes[index] < low) { low = syncTimes[index]; earliest = g; }
        if (ok && syncTimes[index] >= high) { high = syncTimes[index]; latest = g; }
    }
    if (ok && high > low) {
        double perTick = ((double)groups[latest].begin - (double)groups[earliest].begin) / (double)(high - low);
        double slack = 3 * raw.era * perTick;
        for (uint32_t g = 0; ok && g < groupCount; g++) {
            if (raw.rawOf[g] == NONE) continue;
            double expected = (double)groups[earliest].begin + (double)(syncTimes[raw.starts[raw.rawOf[g]] & UINT32_MAX] - low) * perTick;
            ok = perTick > 0 && fabs((double)groups[g].begin - expected) <= slack;
        }
    }
    free(syncTimes);
    if (!ok) return coreFailed(@"paired groups start at different times in the raw trace and in Xcode's list");
    return raw.coreOK = YES;
}

// ---- SIMD-group facts
// Group metadata, from cliqueFromCliqueIndex:{core, group}: begin u64 @0, end u64 @8, instructions u32 @16,
// position index u32 @32 (UINT32_MAX if none), dispatch ids u32 @44 and @48.
// Position record, 19 bytes packed: threadgroup x, y, z (u32), size x, y, z (u16), simdgroup index (u8).

typedef struct { uint32_t x, y, z; uint16_t size[3]; uint8_t simdgroup; } Position;

static const uint8_t *positionTable; static uint64_t positionCount;

static GroupFacts groupFacts(id trace, NSArray *cores, uint32_t core, uint32_t group) {
    uint32_t key[2] = { core, group };
    GroupFacts facts = { 0, 0, [cores[core] firstPCForCliqueAtIndex:group], core, group, 0, NONE, 0, 0, NO };
    const uint8_t *meta = [trace cliqueFromCliqueIndex:key];
    if (!meta) return facts;
    memcpy(&facts.begin, meta, 8);
    memcpy(&facts.end, meta + 8, 8);
    memcpy(&facts.instructions, meta + 16, 4);
    memcpy(&facts.position, meta + 32, 4);
    memcpy(&facts.dispatch, meta + 44, 4);
    memcpy(&facts.encoder, meta + 48, 4);
    facts.ok = facts.begin <= facts.end;
    return facts;
}

static BOOL positionAt(uint32_t index, Position *out) {
    if (!positionTable || index >= positionCount) return NO;
    const uint8_t *record = positionTable + (size_t)index * 19;
    memcpy(&out->x, record, 4); memcpy(&out->y, record + 4, 4); memcpy(&out->z, record + 8, 4);
    memcpy(out->size, record + 12, 6);
    out->simdgroup = record[18];
    return YES;
}

static NSString *threadgroupKey(const GroupFacts *facts, const Position *p) {
    return [NSString stringWithFormat:@"%llx:%u:%u:%u:%u:%u", facts->pc, facts->dispatch, facts->encoder, p->x, p->y, p->z];
}

// Accept position indices only if, across the replay, each is in range and used once, simdgroup indices are
// unique and in bounds within a threadgroup (32 threads per SIMD group), and a threadgroup stays on one core.
static BOOL positionsConsistent(const GroupFacts *all, size_t count, NSString **why) {
    if (!positionTable || !positionCount) { *why = @"Xcode recorded no compute positions"; return NO; }
    uint8_t *used = calloc(positionCount, 1);
    NSMutableDictionary<NSString *, NSNumber *> *owner = [NSMutableDictionary dictionary];   // threadgroup -> core
    NSMutableSet<NSString *> *members = [NSMutableSet set];                                   // threadgroup + simdgroup
    BOOL ok = YES;
    size_t mapped = 0;
    for (size_t i = 0; ok && i < count; i++) {
        if (all[i].position == NONE) continue;
        Position p;
        if (!positionAt(all[i].position, &p) || used[all[i].position]) { *why = @"position indices are out of range or repeated"; ok = NO; break; }
        used[all[i].position] = 1;
        mapped++;
        NSString *threadgroup = threadgroupKey(&all[i], &p);
        uint32_t threads = (uint32_t)p.size[0] * p.size[1] * p.size[2];
        if (p.simdgroup >= (threads + 31) / 32) { *why = @"a simdgroup index exceeds its threadgroup's size"; ok = NO; break; }
        NSNumber *core = owner[threadgroup];
        if (core && core.unsignedIntValue != all[i].core) { *why = @"a threadgroup's groups are on different cores"; ok = NO; break; }
        owner[threadgroup] = @(all[i].core);
        NSString *member = [threadgroup stringByAppendingFormat:@"/%u", p.simdgroup];
        if ([members containsObject:member]) { *why = @"a simdgroup index repeats inside a threadgroup"; ok = NO; break; }
        [members addObject:member];
    }
    free(used);
    if (ok && !mapped) { *why = @"no group refers to a compute position"; ok = NO; }
    return ok;
}

// ---- per-group aggregation

typedef struct { uint32_t binary; uint64_t size; double *retire, *blocked; uint64_t *hits; } Tally;
static Tally tallies[64]; static int tallyCount;

static Tally *tallyFor(uint32_t binary, uint32_t instruction) {
    Tally *tally = NULL;
    for (int i = 0; i < tallyCount; i++) if (tallies[i].binary == binary) { tally = &tallies[i]; break; }
    if (!tally) {
        if (tallyCount == 64) { fprintf(stderr, "more than 64 shader binaries in one SIMD group\n"); exit(1); }
        tally = &tallies[tallyCount++];
        *tally = (Tally){ binary, 0, NULL, NULL, NULL };
    }
    if (instruction >= tally->size) {
        uint64_t size = tally->size ? tally->size : 1024;
        while (size <= instruction) size *= 2;
        tally->retire = realloc(tally->retire, size * sizeof(double));
        tally->blocked = realloc(tally->blocked, size * sizeof(double));
        tally->hits = realloc(tally->hits, size * sizeof(uint64_t));
        if (!tally->retire || !tally->blocked || !tally->hits) { fprintf(stderr, "out of memory\n"); exit(1); }
        for (uint64_t i = tally->size; i < size; i++) { tally->retire[i] = tally->blocked[i] = 0; tally->hits[i] = 0; }
        tally->size = size;
    }
    return tally;
}

static void resetTallies(void) {
    for (int i = 0; i < tallyCount; i++) { free(tallies[i].retire); free(tallies[i].blocked); free(tallies[i].hits); }
    tallyCount = 0;
}

// A stretch of a group's lifetime: a retiring window, a blocked span, or a bucket of both after coarsening.
typedef struct {
    uint64_t start, end; double retire; uint64_t instructions; uint32_t windows;
    uint32_t topBinary, topInstruction;  // run that retired most
    uint32_t nextBinary, nextInstruction;  // first instruction retired after the blocked time
    double topWeight, blockedWeight;
    uint8_t cause;  // blocked stretch: reason of the advance before it (NO_REASON without raw events)
} Segment;

static Segment *segments; static size_t segmentCount, segmentCapacity;

static void addSegment(Segment segment) {
    if (segmentCount == segmentCapacity) segments = grow(segments, &segmentCapacity, sizeof(Segment));
    segments[segmentCount++] = segment;
}

// Blocked stretches by site: reason, last instruction retired before, first retired after -> [count, ns].
static NSMutableDictionary<NSString *, NSMutableArray<NSNumber *> *> *sites;

static void addSite(uint8_t cause, const Run *before, const Run *after, double gap) {
    NSString *key = [NSString stringWithFormat:@"%u %d %d %u %u", cause, before ? (int)before->binary : -1,
                     before ? (int)(before->start + before->length - 1) : -1, after->binary, after->start];
    NSMutableArray<NSNumber *> *site = sites[key];
    if (!site) sites[key] = site = [@[ @0, @0.0 ] mutableCopy];
    site[0] = @(site[0].unsignedLongLongValue + 1);
    site[1] = @(site[1].doubleValue + gap);
}

// One pass over the trace. A window that retired instructions counts as retiring for its whole length;
// the rest of the lifetime is blocked time, charged to the instruction that retired next. `lead`: per packet,
// the reason of the advance before it (NULL without raw events).
static void aggregate(uint64_t begin, uint64_t end, const uint8_t *lead, double *retireTotal, double *tailBlocked) {
    segmentCount = 0;
    resetTallies();
    [sites removeAllObjects];
    uint64_t previousEnd = begin;
    *retireTotal = 0;
    for (size_t p = 0; p < packetCount; p++) {
        size_t first = packets[p].firstRun, stop = p + 1 < packetCount ? packets[p + 1].firstRun : runCount;
        uint64_t ts = packets[p].ts, next = packets[p].next;
        if (ts > previousEnd) {
            double gap = (double)(ts - previousEnd);
            Segment blocked = { previousEnd, ts, 0, 0, 0, NONE, NONE, NONE, NONE, 0, gap, lead ? lead[p] : NO_REASON };
            if (first < stop) {
                blocked.nextBinary = runs[first].binary; blocked.nextInstruction = runs[first].start;
                tallyFor(runs[first].binary, runs[first].start)->blocked[runs[first].start] += gap;
                if (lead) addSite(lead[p], first ? &runs[first - 1] : NULL, &runs[first], gap);
            }
            addSegment(blocked);
            previousEnd = ts;
        }
        uint64_t from = ts > previousEnd ? ts : previousEnd, to = next < end ? next : end;
        double dt = to > from ? (double)(to - from) : 0;
        uint64_t total = 0;
        for (size_t r = first; r < stop; r++) total += (uint64_t)runs[r].length * runs[r].hits;
        Segment window = { from, to > from ? to : from, dt, packets[p].count, 1, NONE, NONE, NONE, NONE, 0, 0, NO_REASON };
        for (size_t r = first; r < stop; r++) {
            Tally *tally = tallyFor(runs[r].binary, runs[r].start + runs[r].length - 1);
            double each = total ? dt * runs[r].hits / (double)total : 0;
            for (uint32_t k = 0; k < runs[r].length; k++) {
                tally->retire[runs[r].start + k] += each;
                tally->hits[runs[r].start + k] += runs[r].hits;
            }
            double weight = (double)runs[r].length * runs[r].hits;
            if (weight > window.topWeight) { window.topWeight = weight; window.topBinary = runs[r].binary; window.topInstruction = runs[r].start; }
        }
        *retireTotal += dt;
        if (dt > 0) addSegment(window);
        if (to > previousEnd) previousEnd = to;
    }
    *tailBlocked = end > previousEnd ? (double)(end - previousEnd) : 0;
    if (end > previousEnd) addSegment((Segment){ previousEnd, end, 0, 0, 0, NONE, NONE, NONE, NONE, 0, *tailBlocked, NO_REASON });
}

// Merge the lane into `limit` equal buckets.
static BOOL coarsen(uint64_t begin, uint64_t end, size_t limit) {
    if (segmentCount <= limit || end <= begin) return NO;
    Segment *out = calloc(limit, sizeof(Segment));
    double width = (double)(end - begin) / (double)limit;
    for (size_t b = 0; b < limit; b++) {
        out[b].start = begin + (uint64_t)(b * width);
        out[b].end = b + 1 == limit ? end : begin + (uint64_t)((b + 1) * width);
        out[b].topBinary = out[b].topInstruction = out[b].nextBinary = out[b].nextInstruction = NONE;
        out[b].cause = NO_REASON;
    }
    for (size_t i = 0; i < segmentCount; i++) {  // split across the buckets it overlaps
        Segment *s = &segments[i];
        if (s->end <= s->start) continue;
        double length = (double)(s->end - s->start);
        size_t first = (size_t)((double)(s->start - begin) / width), last = (size_t)((double)(s->end - 1 - begin) / width);
        if (first >= limit) first = limit - 1;
        if (last >= limit) last = limit - 1;
        out[first].instructions += s->instructions;
        out[first].windows += s->windows;
        for (size_t k = first; k <= last; k++) {
            Segment *bucket = &out[k];
            uint64_t from = s->start > bucket->start ? s->start : bucket->start, to = s->end < bucket->end ? s->end : bucket->end;
            if (to <= from) continue;
            double share = (double)(to - from) / length;
            double retire = s->retire * share, blocked = s->blockedWeight * share;
            bucket->retire += retire;
            if (retire > bucket->topWeight && s->topBinary != NONE) {
                bucket->topWeight = retire; bucket->topBinary = s->topBinary; bucket->topInstruction = s->topInstruction;
            }
            if (blocked > bucket->blockedWeight) {
                bucket->blockedWeight = blocked; bucket->nextBinary = s->nextBinary; bucket->nextInstruction = s->nextInstruction;
                bucket->cause = s->cause;
            }
        }
    }
    free(segments);
    segments = out; segmentCount = segmentCapacity = limit;
    return YES;
}

// ---- re-timing a group from its raw events

static Packet *xcodePackets; static uint64_t *xcodeLow, *xcodeHigh; static size_t xcodeCount, xcodeCapacity;
static uint8_t *leadReason; static size_t leadCapacity;
static uint64_t reasonCounts[REASONS];

typedef struct { uint64_t pulse, instructions; double ns, rate; BOOL known; } Stamp;  // rate: ns per GPU cycle there
typedef struct { uint64_t low, high; uint32_t count, stamp; uint8_t reason; BOOL heartbeat; } Advance;

// Replace Xcode's windows (packets, runs) with one packet per pulse window built from the group's raw events,
// and keep Xcode's windows with their corrected times for moveSpans. NO leaves everything as Xcode gave it.
static int byValue(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static BOOL retime(const GroupFacts *facts, uint64_t *end) {
    uint32_t r = facts->group < raw.groupCount ? raw.rawOf[facts->group] : NONE;
    if (r == NONE || !packetCount) return NO;
    uint64_t trace = raw.traces[r];
    uint64_t advanceCount = raw.advanceCount(raw.data, trace), stampCount = raw.stampCount(raw.data, trace);
    uint64_t eventCount = raw.eventCount(raw.data, trace), instructions = 0;
    for (size_t i = 0; i < runCount; i++) {
        if (runs[i].hits != 1) return NO;
        instructions += runs[i].length;
    }
    if (!advanceCount || !stampCount || advanceCount > UINT32_MAX || stampCount > UINT32_MAX) return NO;
    uint16_t *counts = malloc(advanceCount * sizeof(uint16_t));
    uint8_t *reasons = malloc(advanceCount), *codes = calloc(eventCount / 4 + 2, 1);
    uint64_t *references = malloc(stampCount * sizeof(uint64_t));
    Stamp *stamps = calloc(stampCount, sizeof(Stamp));
    double *rates = malloc(stampCount * sizeof(double));
    Advance *advances = malloc(advanceCount * sizeof(Advance));
    Packet *newPackets = malloc(advanceCount * sizeof(Packet));
    uint64_t *packetStart = malloc((advanceCount + 1) * sizeof(uint64_t)), *packetLow = malloc(advanceCount * sizeof(uint64_t));
    uint8_t *newLead = malloc(advanceCount);
    Run *newRuns = malloc((runCount + advanceCount) * sizeof(Run));
    BOOL ok = NO;
    raw.advances(raw.data, trace, counts, 0, advanceCount);
    raw.reasons(raw.data, trace, reasons, 0, advanceCount);
    raw.stamps(raw.data, trace, references, 0, stampCount);
    raw.events(raw.data, trace, codes, 0, (eventCount + 3) / 4);

    // events -> advances, each under its timestamp
    uint64_t a = 0, t = 0, total = 0;
    BOOL fresh = NO, valid = YES;
    for (uint64_t e = 0; valid && e < eventCount; e++) {
        uint8_t code = (codes[e / 4] >> ((e % 4) * 2)) & 3;
        if (code == 2) {
            valid = t < stampCount && (references[t] >> 32) < raw.pulseCount;
            if (valid) { stamps[t].pulse = references[t] >> 32; t++; fresh = YES; }
        } else if (code == 0) {
            valid = t && a < advanceCount && reasons[a] < REASONS;
            if (valid) {
                advances[a] = (Advance){ 0, 0, counts[a], (uint32_t)(t - 1), reasons[a], fresh && reasons[a] == 0 };
                stamps[t - 1].instructions += counts[a];
                total += counts[a++];
                fresh = NO;
            }
        } else if (code == 3) {
            valid = NO;
        }
    }
    if (!valid || a != advanceCount || t != stampCount || total != instructions) goto done;

    // Xcode's window for a timestamp's instructions starts at the group's previous timestamp and lasts one pulse:
    // that gives the timestamp's time and the clock rate there. The GPU clock can change speed, so no rate is
    // carried across a group.
    size_t q = 0, rated = 0;
    for (uint64_t s = 0; s < stampCount; s++) {
        if (!stamps[s].instructions) continue;
        if (q == packetCount) goto done;
        uint64_t ts = packets[q].ts, length = packets[q].next - ts, got = 0;
        while (q < packetCount && got < stamps[s].instructions && packets[q].ts == ts) got += packets[q++].count;
        if (got != stamps[s].instructions) goto done;
        Stamp *anchor = &stamps[s ? s - 1 : 0];
        if (anchor->known) continue;
        uint64_t pulse = anchor->pulse, width = pulse + 1 < raw.pulseCount ? raw.pulseTimes[pulse + 1] - raw.pulseTimes[pulse] : 0;
        if (!width || width > 4 * (uint64_t)raw.pulse) width = raw.pulse;
        *anchor = (Stamp){ anchor->pulse, anchor->instructions, (double)ts, (double)length / (double)width, YES };
        rates[rated++] = anchor->rate;
    }
    if (q != packetCount || !rated) goto done;
    qsort(rates, rated, sizeof(double), byValue);
    double typical = rates[rated / 2];
    if (!(typical > 0)) goto done;
    Stamp *last = &stamps[stampCount - 1];
    if (!last->known && facts->ok) *last = (Stamp){ last->pulse, last->instructions, (double)facts->end, typical, YES };
    int64_t near = -1;
    for (uint64_t s = 0; s < stampCount && near < 0; s++) if (stamps[s].known) near = (int64_t)s;
    for (uint64_t s = 0; s < stampCount; s++) {
        Stamp *stamp = &stamps[s];
        if (stamp->known) {
            if (!(stamp->rate > typical / 2 && stamp->rate < typical * 2)) stamp->rate = typical;
            near = (int64_t)s;
            continue;
        }
        // the few timestamps Xcode shows no window for: from the nearest one it does
        stamp->rate = stamps[near].rate;
        stamp->ns = stamps[near].ns + ((double)raw.pulseTimes[stamp->pulse] - (double)raw.pulseTimes[stamps[near].pulse]) * stamp->rate;
    }

    // each advance's pulse window, in ns
    for (uint64_t i = 0; i < advanceCount; i++) {
        Stamp *stamp = &stamps[advances[i].stamp];
        uint64_t pulse = stamp->pulse, at = raw.pulseTimes[pulse], from, to;
        if (advances[i].heartbeat) { from = pulse ? raw.pulseTimes[pulse - 1] : at - raw.pulse; to = at; }
        else { from = at; to = pulse + 1 < raw.pulseCount ? raw.pulseTimes[pulse + 1] : at + raw.pulse; }
        if (to <= from || to - from > raw.pulse) {  // a break in the pulse train: one pulse at most
            if (advances[i].heartbeat) from = at - raw.pulse; else to = at + raw.pulse;
        }
        double low = stamp->ns + ((double)from - (double)at) * stamp->rate, high = stamp->ns + ((double)to - (double)at) * stamp->rate;
        advances[i].low = low > 0 ? (uint64_t)llround(low) : 0;
        advances[i].high = (uint64_t)llround(high > low + 1 ? high : low + 1);
        packetLow[i] = from;  // reused below as the window's identity
    }

    // One packet per window; runs split at the window boundaries. The GPU clock can stop between two pulses, so
    // advances share a packet only if their windows also overlap in time.
    size_t packetsMade = 0, runsMade = 0, run = 0;
    uint32_t used = 0;
    uint64_t position = 0, currentWindow = UINT64_MAX;
    uint8_t previous = GROUP_START;
    memset(reasonCounts, 0, sizeof reasonCounts);
    for (uint64_t i = 0; i < advanceCount; i++) {
        if (!packetsMade || packetLow[i] != currentWindow || advances[i].low >= newPackets[packetsMade - 1].next) {
            currentWindow = packetLow[i];
            newPackets[packetsMade] = (Packet){ advances[i].low, advances[i].high, 0, (uint32_t)runsMade };
            newLead[packetsMade] = previous;
            packetStart[packetsMade++] = position;
        }
        Packet *packet = &newPackets[packetsMade - 1];
        if (advances[i].high > packet->next) packet->next = advances[i].high;
        uint32_t need = advances[i].count;
        packet->count += need;
        while (need) {
            Run *source = &runs[run];
            uint32_t take = source->length - used < need ? source->length - used : need;
            Run *tail = runsMade > packet->firstRun ? &newRuns[runsMade - 1] : NULL;
            if (tail && tail->binary == source->binary && tail->start + tail->length == source->start + used) tail->length += take;
            else newRuns[runsMade++] = (Run){ source->start + used, take, 1, source->binary };
            used += take; need -= take; position += take;
            if (used == source->length) { run++; used = 0; }
        }
        reasonCounts[advances[i].reason]++;
        previous = advances[i].reason;
    }
    packetStart[packetsMade] = position;

    // Xcode's windows, with the corrected time of their first and last instruction
    while (xcodeCapacity < packetCount) {
        xcodeCapacity = xcodeCapacity ? xcodeCapacity * 2 : 4096;
        xcodePackets = realloc(xcodePackets, xcodeCapacity * sizeof(Packet));
        xcodeLow = realloc(xcodeLow, xcodeCapacity * sizeof(uint64_t));
        xcodeHigh = realloc(xcodeHigh, xcodeCapacity * sizeof(uint64_t));
    }
    memcpy(xcodePackets, packets, packetCount * sizeof(Packet));
    xcodeCount = packetCount;
    uint64_t at = 0; size_t w = 0;
    for (size_t k = 0; k < xcodeCount; k++) {
        while (w + 1 < packetsMade && packetStart[w + 1] <= at) w++;
        xcodeLow[k] = newPackets[w].ts;
        at += xcodePackets[k].count;
        while (w + 1 < packetsMade && packetStart[w + 1] < at) w++;
        xcodeHigh[k] = newPackets[w].next;
    }

    while (packetCapacity < packetsMade) packets = grow(packets, &packetCapacity, sizeof(Packet));
    while (runCapacity < runsMade) runs = grow(runs, &runCapacity, sizeof(Run));
    while (leadCapacity < packetsMade) leadReason = grow(leadReason, &leadCapacity, 1);
    memcpy(packets, newPackets, packetsMade * sizeof(Packet)); packetCount = packetsMade;
    memcpy(runs, newRuns, runsMade * sizeof(Run)); runCount = runsMade;
    memcpy(leadReason, newLead, packetsMade);
    if (packets[packetCount - 1].next > *end) *end = packets[packetCount - 1].next;
    ok = YES;
done:
    free(counts); free(reasons); free(codes); free(references); free(stamps); free(rates); free(advances);
    free(newPackets); free(packetStart); free(packetLow); free(newLead); free(newRuns);
    return ok;
}

// ---- function and loop spans
// Nodes are read through accessors: Xcode's JSON encoder crashes on some trees.

typedef struct { uint64_t start, end; uint32_t label; uint16_t depth, marker; } Span;
static Span *spans; static size_t spanCount, spanCapacity;
static NSString *markerText;  // functions whose name contains this are markers
static NSMutableArray *labels; static NSMutableDictionary<NSString *, NSNumber *> *labelIndex;

static NSString *text(id value) {
    if ([value isKindOfClass:NSString.class]) return value;
    return value ? [value description] : @"";
}

static uint32_t labelFor(NSString *key, NSDictionary *facts) {
    NSNumber *known = labelIndex[key];
    if (known) return known.unsignedIntValue;
    labelIndex[key] = @(labels.count);
    [labels addObject:facts];
    return (uint32_t)(labels.count - 1);
}

static void collectSpans(id node, int depth) {
    const char *class = object_getClassName(node);
    BOOL function = strstr(class, "FunctionNode") != NULL, loop = strstr(class, "LoopNode") != NULL;
    int childDepth = depth;
    if (function || loop) {
        uint32_t count = [node timestampCount];
        const uint64_t *starts = [node startTimestamps], *ends = [node endTimestamps];
        if (count && starts && ends) {
            uint32_t label;
            BOOL marker = NO;
            if (function) {
                const uint32_t *location = [node location];
                BOOL known = location && ![node synthesized];
                Ivar stored = class_getInstanceVariable(object_getClass(node), "_debugFunctionName");
                id fallback = stored ? object_getIvar(node, stored) : nil;
                NSString *name = known ? text([node debugFunctionName]) :
                                 [fallback isKindOfClass:NSString.class] ? fallback : @"(no debug information)";
                NSString *file = known ? text([node debugFilePath]) : @"";
                uint32_t line = known ? location[2] : 0, column = known ? location[3] : 0;
                BOOL inlined = [node inlined];
                marker = markerText.length && [name rangeOfString:markerText].location != NSNotFound;
                label = labelFor([NSString stringWithFormat:@"F|%@|%@|%u|%u|%d", name, file, line, column, inlined],
                                 @{ @"kind": @"function", @"name": name, @"file": file, @"line": @(line), @"column": @(column),
                                    @"inlined": @(inlined), @"marker": @(marker) });
            } else {
                uint32_t a = [node instructionBegin], b = [node instructionEnd], n = [node loopCount];
                label = labelFor([NSString stringWithFormat:@"L|%u|%u|%u", a, b, n],
                                 @{ @"kind": @"loop", @"instruction_begin": @(a), @"instruction_end": @(b), @"loop_count": @(n) });
            }
            for (uint32_t i = 0; i < count; i++) {
                if (ends[i] < starts[i]) continue;
                if (spanCount == spanCapacity) spans = grow(spans, &spanCapacity, sizeof(Span));
                spans[spanCount++] = (Span){ starts[i], ends[i], label, (uint16_t)(depth > 65535 ? 65535 : depth), marker };
            }
        }
        childDepth = depth + 1;
    }
    if (depth < 400 && [node respondsToSelector:@selector(children)]) {
        for (id child in [node children]) collectSpans(child, childDepth);
    }
}

// Xcode's spans start on its window starts and end on its window ends: move both to the corrected times.
static void moveSpans(uint64_t begin, uint64_t finish) {
    for (size_t i = 0; i < spanCount; i++) {
        size_t low = 0, high = xcodeCount;
        while (low < high) { size_t mid = (low + high) / 2; if (xcodePackets[mid].ts < spans[i].start) low = mid + 1; else high = mid; }
        uint64_t start = xcodeLow[low < xcodeCount ? low : xcodeCount - 1];
        low = 0; high = xcodeCount;
        while (low < high) { size_t mid = (low + high) / 2; if (xcodePackets[mid].next <= spans[i].end) low = mid + 1; else high = mid; }
        uint64_t end = low ? xcodeHigh[low - 1] : xcodeLow[0];
        if (start < begin) start = begin;
        if (end > finish) end = finish;
        spans[i].start = start;
        spans[i].end = end > start ? end : start;
    }
}

static int byLengthDescending(const void *a, const void *b) {
    uint64_t x = ((const Span *)a)->end - ((const Span *)a)->start, y = ((const Span *)b)->end - ((const Span *)b)->start;
    return x < y ? 1 : x > y ? -1 : 0;
}

static int byStart(const void *a, const void *b) {
    const Span *x = a, *y = b;
    if (x->start != y->start) return x->start < y->start ? -1 : 1;
    if (x->depth != y->depth) return x->depth < y->depth ? -1 : 1;
    return x->end > y->end ? -1 : x->end < y->end ? 1 : 0;
}

// Keep all marker spans and at most `limit` others: outer nesting levels first, then the longest of the next.
static size_t pruneSpans(size_t limit) {
    size_t total = spanCount, plain = 0;
    for (size_t i = 0; i < spanCount; i++) plain += !spans[i].marker;
    if (plain > limit) {
        size_t perDepth[64] = { 0 };
        for (size_t i = 0; i < spanCount; i++) if (!spans[i].marker) perDepth[spans[i].depth < 63 ? spans[i].depth : 63]++;
        size_t kept = 0; int cut = 0;
        while (cut < 64 && kept + perDepth[cut] <= limit) kept += perDepth[cut++];
        size_t write = 0, partial = 0, others = 0;
        Span *edge = malloc((cut < 64 ? perDepth[cut] : 0) * sizeof(Span) + 1);
        for (size_t i = 0; i < spanCount; i++) {
            int depth = spans[i].depth < 63 ? spans[i].depth : 63;
            if (spans[i].marker) spans[write++] = spans[i];
            else if (depth < cut) { spans[write++] = spans[i]; others++; }
            else if (depth == cut) edge[partial++] = spans[i];
        }
        qsort(edge, partial, sizeof(Span), byLengthDescending);
        for (size_t i = 0; i < partial && others < limit; i++, others++) spans[write++] = edge[i];
        free(edge);
        spanCount = write;
    }
    qsort(spans, spanCount, sizeof(Span), byStart);
    return total;
}

// ---- output

static NSNumber *optional(uint32_t value) { return value == NONE ? (id)NSNull.null : @(value); }

// Debug tables. A range's `chain` locations start at `location`: the kernel line first, the innermost inlined
// function last.
static NSDictionary *debugTables(id binary) {
    NSMutableArray *locations = [NSMutableArray array];
    NSMutableArray *ranges = [NSMutableArray array];
    @try {
        uint64_t count = [binary debugLocationCount];
        const uint32_t *raw = [binary debugLocations];
        for (uint64_t i = 0; raw && i < count && i < 4000000; i++) {
            [locations addObject:@[ text([binary debugFilePathForDebugLocationAtIndex:(uint32_t)i]),
                                    text([binary debugFunctionNameForDebugLocationAtIndex:(uint32_t)i]),
                                    @(raw[i * 4 + 2]), @(raw[i * 4 + 3]) ]];
        }
        uint64_t rangeCount = [binary debugBinaryRangeCount];
        const uint8_t *rangeBytes = [binary debugBinaryRanges];
        uint64_t chained = 0;
        for (uint64_t i = 0; rangeBytes && i < rangeCount && i < 4000000; i++) {
            // packed: first instruction u32, byte offset u64, byte length u64, location u32, chain u32
            uint32_t first, location, chain; uint64_t offset, length;
            const uint8_t *record = rangeBytes + i * 28;
            memcpy(&first, record, 4); memcpy(&offset, record + 4, 8); memcpy(&length, record + 12, 8);
            memcpy(&location, record + 20, 4); memcpy(&chain, record + 24, 4);
            [ranges addObject:@[ @(first), @(offset), @(length), @(location), @(chain) ]];
            chained += chain;
        }
        // chains are valid only if they tile the location table
        return @{ @"locations": locations, @"ranges": ranges, @"instructions_total": @([binary instructionInfoCount]),
                  @"inline_chains": @(rangeCount && chained == count) };
    } @catch (NSException *exception) {
        return @{ @"error": exception.reason ?: @"debug tables unavailable" };
    }
}

static NSDictionary *instructionFacts(id binary, uint32_t instruction) {
    NSMutableDictionary *facts = [NSMutableDictionary dictionary];
    @try {
        facts[@"address"] = @([binary addressForInstructionAtIndex:instruction]);
        if (instruction < [binary instructionInfoCount]) {
            uint32_t range = [binary binaryRangeIndexForInstructionIndex:instruction];
            if (range != NONE) facts[@"range"] = @(range);
            // Xcode's undocumented 28-byte instruction record: four u32, six u16.
            const uint8_t *info = [binary respondsToSelector:@selector(instructionInfo)] ? [binary instructionInfo] : NULL;
            if (info) {
                uint32_t words[4]; uint16_t halves[6];
                memcpy(words, info + (size_t)instruction * 28, 16); memcpy(halves, info + (size_t)instruction * 28 + 16, 12);
                facts[@"info"] = @[ @(words[0]), @(words[1]), @(words[2]), @(words[3]), @(halves[0]), @(halves[1]), @(halves[2]),
                                    @(halves[3]), @(halves[4]), @(halves[5]) ];
            }
            if ([binary respondsToSelector:@selector(getNeuralAcceleratorMetadata:)]) {
                AcceleratorFacts accelerator = [binary getNeuralAcceleratorMetadata:instruction];
                BOOL any = NO;
                NSMutableArray *fields = [NSMutableArray array];
                for (int k = 0; k < 6; k++) { [fields addObject:@(accelerator.field[k])]; any |= accelerator.field[k] != 0; }
                if (any) facts[@"accelerator"] = fields;
            }
        }
    } @catch (NSException *exception) {
        facts[@"error"] = exception.reason ?: @"lookup failed";
    }
    return facts;
}

// GPU-wide counter series: name -> timestamps and values.
static NSDictionary *timelineCounters(id trace) {
    NSMutableDictionary *out = [NSMutableDictionary dictionary];
    @try {
        id container = [trace respondsToSelector:@selector(timelineCounters)] ? [trace timelineCounters] : nil;
        id counters = [container respondsToSelector:@selector(counters)] ? [container counters] : nil;
        if (![counters isKindOfClass:NSDictionary.class]) return out;
        for (NSString *name in counters) {
            id counter = counters[name];
            uint64_t count = [counter sampleCount];
            const double *values = [counter values];
            const uint64_t *times = [counter timestamps];
            if (!count || !values || !times || count > 5000000) continue;
            NSMutableArray *t = [NSMutableArray arrayWithCapacity:count], *v = [NSMutableArray arrayWithCapacity:count];
            for (uint64_t i = 0; i < count; i++) { [t addObject:@(times[i])]; [v addObject:@(values[i] == values[i] ? values[i] : 0)]; }
            out[name] = @{ @"timestamps": t, @"values": v };
        }
    } @catch (NSException *exception) {
        [out removeAllObjects];
    }
    return out;
}

static BOOL writeJSON(id object, NSString *path) {
    NSData *data = [NSJSONSerialization dataWithJSONObject:object options:0 error:NULL];
    return data && [data writeToFile:path atomically:YES];
}

static BOOL readNumber(const char *value, uint64_t *number) {
    char *end;
    errno = 0;
    *number = strtoull(value, &end, 0);
    return *value && !*end && errno != ERANGE;
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc < 4) {
            return fail(@"Usage: iket_decode PROFILE.gpuprofiler_raw OUTPUT_DIR Xcode.app [--pc-range BEGIN:END ...] "
                        @"[--groups-per-core N] [--max-groups N] [--cores A,B,...] [--lane-segments N] "
                        @"[--max-spans N] [--markers TEXT] [--windows] [--no-table] "
                        @"[--events GEN:VARIANT:REVISION:PULSE:ERA:COUNT]");
        }
        // Address ranges of the shaders to decode. Driver helper shaders have no debug tables.
        uint64_t perCore = 4, maxGroups = 4000, laneSegments = 2000, maxSpans = 4000;
        NSMutableArray<NSArray<NSNumber *> *> *pcRanges = [NSMutableArray array];
        NSMutableSet<NSNumber *> *onlyCores = nil;
        BOOL writeTable = YES, writeWindows = NO;
        for (int i = 4; i < argc; i++) {
            NSString *option = @(argv[i]);
            if ([option isEqualToString:@"--no-table"]) { writeTable = NO; continue; }
            if ([option isEqualToString:@"--windows"]) { writeWindows = YES; continue; }
            if (i + 1 >= argc) return fail([NSString stringWithFormat:@"%@ needs a value", option]);
            const char *value = argv[++i];
            if ([option isEqualToString:@"--markers"]) { markerText = @(value); continue; }
            if ([option isEqualToString:@"--events"]) {
                uint32_t *fields[] = { &raw.gen, &raw.variant, &raw.revision, &raw.pulse, &raw.era, &raw.count };
                NSArray<NSString *> *parts = [@(value) componentsSeparatedByString:@":"];
                uint64_t number;
                if (parts.count != 6) return fail([NSString stringWithFormat:@"Malformed --events %s", value]);
                for (int k = 0; k < 6; k++) {
                    if (!readNumber(parts[k].UTF8String, &number) || number > UINT32_MAX) return fail([NSString stringWithFormat:@"Malformed --events %s", value]);
                    *fields[k] = (uint32_t)number;
                }
                if (!raw.pulse) return fail(@"--events needs a pulse period");
                raw.wanted = YES;
                continue;
            }
            if ([option isEqualToString:@"--cores"]) {
                onlyCores = [NSMutableSet set];
                for (NSString *core in [@(value) componentsSeparatedByString:@","]) [onlyCores addObject:@(core.intValue)];
            } else if ([option isEqualToString:@"--pc-range"]) {
                NSArray<NSString *> *ends = [@(value) componentsSeparatedByString:@":"];
                uint64_t begin, end;
                if (ends.count != 2 || !readNumber(ends[0].UTF8String, &begin) || !readNumber(ends[1].UTF8String, &end) || begin >= end) {
                    return fail([NSString stringWithFormat:@"Malformed --pc-range %s", value]);
                }
                [pcRanges addObject:@[ @(begin), @(end) ]];
            } else if (!(([option isEqualToString:@"--groups-per-core"] && readNumber(value, &perCore)) ||
                         ([option isEqualToString:@"--max-groups"] && readNumber(value, &maxGroups)) ||
                         ([option isEqualToString:@"--lane-segments"] && readNumber(value, &laneSegments) && laneSegments >= 16) ||
                         ([option isEqualToString:@"--max-spans"] && readNumber(value, &maxSpans) && maxSpans >= 16))) {
                return fail([NSString stringWithFormat:@"Unknown or malformed option %@ %s", option, value]);
            }
        }
        NSString *directory = @(argv[2]);
        NSString *xcode = @(argv[3]);
        NSString *library = [xcode stringByAppendingPathComponent:
            @"Contents/PlugIns/GPUDebugger.ideplugin/Contents/Frameworks/GTShaderProfiler.framework/Versions/A/GTShaderProfiler"];
        NSString *helper = [xcode stringByAppendingPathComponent:
            @"Contents/Developer/Platforms/MacOSX.platform/Developer/Library/GPUToolsPlatform/PlugIns/GTLLVMHelper"];
        if (![NSFileManager.defaultManager isExecutableFileAtPath:helper]) {
            return fail(@"The selected Xcode's GTLLVMHelper is missing or cannot run.");
        }
        void *profiler = dlopen(library.fileSystemRepresentation, RTLD_NOW | RTLD_LOCAL);
        if (!profiler) return fail([NSString stringWithFormat:@"Loading Xcode shader history framework: %s", dlerror()]);
        Class streamClass = NSClassFromString(@"GTShaderProfilerStreamData");
        Class processorClass = NSClassFromString(@"GTShaderProfilerStreamDataProcessor");
        Class historyClass = NSClassFromString(@"GTMioShaderExecutionHistory");
        Class delegateClass = NSClassFromString(@"GTMioShaderExecutionHistoryDefaultDelegate");
        Class binaryClass = NSClassFromString(@"GTMioShaderBinaryData");
        Class nodeClass = NSClassFromString(@"GTMioShaderExecutionHistoryNode");
        Class functionClass = NSClassFromString(@"GTMioShaderExecutionHistoryFunctionNode");
        Class loopClass = NSClassFromString(@"GTMioShaderExecutionHistoryLoopNode");
        struct { Class class; BOOL classMethod; const char *selector; } needed[] = {
            { streamClass, YES, "dataFromArchivedDataURL:" }, { delegateClass, YES, "shared" },
            { processorClass, NO, "initWithStreamData:llvmHelperPath:" }, { processorClass, NO, "mioData" },
            { historyClass, NO, "initWithTraceData:style:options:delegate:" }, { historyClass, NO, "generateCliqueIndex:uscIndex:" },
            { historyClass, NO, "nodeForStyle:" },
            { nodeClass, NO, "children" }, { nodeClass, NO, "timestampCount" }, { nodeClass, NO, "startTimestamps" },
            { nodeClass, NO, "endTimestamps" },
            { functionClass, NO, "location" }, { functionClass, NO, "inlined" }, { functionClass, NO, "synthesized" },
            { functionClass, NO, "debugFunctionName" }, { functionClass, NO, "debugFilePath" },
            { loopClass, NO, "instructionBegin" }, { loopClass, NO, "instructionEnd" }, { loopClass, NO, "loopCount" },
            { binaryClass, NO, "addressForInstructionAtIndex:" }, { binaryClass, NO, "binaryRangeIndexForInstructionIndex:" },
            { binaryClass, NO, "debugLocations" }, { binaryClass, NO, "debugLocationCount" },
            { binaryClass, NO, "debugBinaryRanges" }, { binaryClass, NO, "debugBinaryRangeCount" },
            { binaryClass, NO, "instructionInfoCount" }, { binaryClass, NO, "debugFilePathForDebugLocationAtIndex:" },
            { binaryClass, NO, "debugFunctionNameForDebugLocationAtIndex:" }, { binaryClass, NO, "index" },
        };
        for (size_t i = 0; i < sizeof needed / sizeof *needed; i++) {
            SEL selector = sel_registerName(needed[i].selector);
            BOOL present = needed[i].class && (needed[i].classMethod ? [needed[i].class respondsToSelector:selector]
                                                                     : [needed[i].class instancesRespondToSelector:selector]);
            if (!present) return fail([NSString stringWithFormat:@"This Xcode build does not expose %s.", needed[i].selector]);
        }
        Class tapped = tappedHistoryClass(historyClass);
        if (!tapped) return fail(@"This Xcode build's instruction-trace callbacks differ from the ones this reader knows.");
        raw.directory = @(argv[1]);
        if (!raw.wanted) raw.problem = @"the replay's GPU description or pulse period was not given";
        BOOL useEvents = raw.wanted && rawSymbols(profiler);
        sites = [NSMutableDictionary dictionary];

        id stream = [streamClass dataFromArchivedDataURL:[NSURL fileURLWithPath:@(argv[1]) isDirectory:YES]];
        if (!stream) return fail(@"Xcode could not open the shader profile archive.");
        id processor = [[processorClass alloc] initWithStreamData:stream llvmHelperPath:helper];
        [processor processStreamData];
        [processor waitUntilFinished];
        id trace = [processor mioData];
        if (![trace respondsToSelector:@selector(uscs)]) return fail(@"Xcode could not decode the shader stream.");
        NSArray *cores = [trace uscs];
        if (!cores.count || cores.count > 4096) return fail(@"The archive has an invalid number of GPU cores.");
        BOOL haveFacts = [trace respondsToSelector:@selector(cliqueFromCliqueIndex:)];
        if ([trace respondsToSelector:@selector(computePositions)] && [trace respondsToSelector:@selector(computePositionCount)]) {
            positionTable = [trace computePositions];
            positionCount = [trace computePositionCount];
        }

        // Pass 1: every SIMD group.
        GroupFacts *all = NULL; size_t allCount = 0, allCapacity = 0;
        NSMutableDictionary<NSNumber *, NSNumber *> *groupsPerShader = [NSMutableDictionary dictionary];
        NSMutableArray *coreFacts = [NSMutableArray array];
        NSMutableArray<NSNumber *> *selected = [NSMutableArray array];  // indices into `all`
        NSMutableArray<NSDictionary<NSNumber *, NSMutableArray<NSNumber *> *> *> *candidates = [NSMutableArray array];
        size_t *coreFirst = calloc(cores.count + 1, sizeof(size_t));  // a core's groups in `all`
        for (uint32_t coreIndex = 0; coreIndex < cores.count; coreIndex++) {
            id core = cores[coreIndex];
            uint64_t count = [core cliquesCount];
            if (count > UINT32_MAX) return fail(@"The archive has an invalid number of SIMD groups.");
            coreFirst[coreIndex] = allCount; coreFirst[coreIndex + 1] = allCount + count;
            NSMutableDictionary<NSNumber *, NSMutableArray<NSNumber *> *> *byShader = [NSMutableDictionary dictionary];
            for (uint32_t index = 0; index < count; index++) {
                GroupFacts facts = haveFacts ? groupFacts(trace, cores, coreIndex, index)
                                             : (GroupFacts){ 0, 0, [core firstPCForCliqueAtIndex:index], coreIndex, index, 0, NONE, 0, 0, NO };
                if (allCount == allCapacity) all = grow(all, &allCapacity, sizeof(GroupFacts));
                all[allCount++] = facts;
                BOOL wanted = !pcRanges.count;
                for (NSArray<NSNumber *> *range in pcRanges) {
                    if (facts.pc >= range[0].unsignedLongLongValue && facts.pc < range[1].unsignedLongLongValue) { wanted = YES; break; }
                }
                if (!wanted) continue;
                NSNumber *key = @(facts.pc);
                groupsPerShader[key] = @(groupsPerShader[key].unsignedLongLongValue + 1);
                if (!byShader[key]) byShader[key] = [NSMutableArray array];
                [byShader[key] addObject:@(allCount - 1)];
            }
            [coreFacts addObject:@{ @"core": @(coreIndex), @"groups": @(count) }];
            if (!onlyCores || [onlyCores containsObject:@(coreIndex)]) [candidates addObject:byShader];
        }
        NSString *positionProblem = nil;
        BOOL positionsValid = haveFacts && positionsConsistent(all, allCount, &positionProblem);

        // Sample per core and shader: whole threadgroups when positions are known, else evenly spaced groups.
        for (NSDictionary<NSNumber *, NSMutableArray<NSNumber *> *> *byShader in candidates) {
            for (NSNumber *pc in byShader) {
                NSArray<NSNumber *> *indices = byShader[pc];
                NSMutableArray<NSMutableArray<NSNumber *> *> *units = [NSMutableArray array];
                NSMutableDictionary<NSString *, NSMutableArray<NSNumber *> *> *byThreadgroup = [NSMutableDictionary dictionary];
                for (NSNumber *index in indices) {
                    Position p;
                    const GroupFacts *facts = &all[index.unsignedLongLongValue];
                    if (positionsValid && facts->position != NONE && positionAt(facts->position, &p)) {
                        NSString *key = threadgroupKey(facts, &p);
                        if (!byThreadgroup[key]) { byThreadgroup[key] = [NSMutableArray array]; [units addObject:byThreadgroup[key]]; }
                        [byThreadgroup[key] addObject:index];
                    } else {
                        [units addObject:[NSMutableArray arrayWithObject:index]];
                    }
                }
                double members = units.count ? (double)indices.count / units.count : 1;
                uint64_t want = (uint64_t)((double)perCore / members + 0.5);
                if (!want) want = 1;
                uint64_t take = want < units.count ? want : units.count;
                for (uint64_t k = 0; k < take; k++) {
                    uint64_t position = take == 1 ? units.count / 2 : (uint64_t)((double)k * (units.count - 1) / (take - 1) + 0.5);
                    [selected addObjectsFromArray:units[position]];
                }
            }
        }
        if (!selected.count) return fail(@"No traced SIMD groups match the selection.");
        if (selected.count > maxGroups) {  // thin evenly
            NSMutableArray *thinned = [NSMutableArray array];
            for (uint64_t k = 0; k < maxGroups; k++) [thinned addObject:selected[(NSUInteger)((double)k * (selected.count - 1) / (maxGroups - 1) + 0.5)]];
            selected = thinned;
        }
        NSMutableSet<NSString *> *threadgroups = [NSMutableSet set];
        NSMutableSet<NSString *> *threadgroupSizes = [NSMutableSet set];
        NSMutableDictionary<NSString *, NSNumber *> *dispatchNumbers = [NSMutableDictionary dictionary];  // in trace order
        uint32_t *dispatchOf = calloc(allCount ? allCount : 1, sizeof(uint32_t));

        NSString *tablePath = [directory stringByAppendingPathComponent:@"cliques.bin"];
        FILE *table = (writeTable && haveFacts) ? fopen(tablePath.fileSystemRepresentation, "wb") : NULL;
        for (size_t i = 0; i < allCount; i++) {
            Position p = { NONE, NONE, NONE, { 0, 0, 0 }, 0 };
            BOOL placed = positionsValid && all[i].position != NONE && positionAt(all[i].position, &p);
            dispatchOf[i] = NONE;
            if (placed) {
                [threadgroups addObject:threadgroupKey(&all[i], &p)];
                [threadgroupSizes addObject:[NSString stringWithFormat:@"%ux%ux%u", p.size[0], p.size[1], p.size[2]]];
                NSString *dispatch = [NSString stringWithFormat:@"%llx:%u:%u", all[i].pc, all[i].dispatch, all[i].encoder];
                if (!dispatchNumbers[dispatch]) dispatchNumbers[dispatch] = @(dispatchNumbers.count);
                dispatchOf[i] = dispatchNumbers[dispatch].unsignedIntValue;
            }
            if (!table) continue;
            uint32_t head[2] = { all[i].core, all[i].group };
            uint64_t body[3] = { all[i].begin, all[i].end, all[i].pc };
            uint32_t tail[7] = { all[i].instructions, all[i].ok, placed ? p.x : NONE, placed ? p.y : NONE, placed ? p.z : NONE,
                                 placed ? p.simdgroup : NONE, dispatchOf[i] };
            fwrite(head, 4, 2, table); fwrite(body, 8, 3, table); fwrite(tail, 4, 7, table);
        }
        if (table) fclose(table);

        // Pass 2: sampled groups.
        binaryObjects = [NSMutableDictionary dictionary];
        labels = [NSMutableArray array];
        labelIndex = [NSMutableDictionary dictionary];
        NSMutableDictionary<NSNumber *, NSMutableDictionary *> *seenInstructions = [NSMutableDictionary dictionary];
        NSMutableDictionary<NSData *, NSNumber *> *patternIndex = writeWindows ? [NSMutableDictionary dictionary] : nil;
        NSMutableArray *patterns = writeWindows ? [NSMutableArray array] : nil;
        id delegate = [delegateClass shared];
        FILE *groups = fopen([directory stringByAppendingPathComponent:@"groups.jsonl"].fileSystemRepresentation, "wb");
        FILE *windows = writeWindows ? fopen([directory stringByAppendingPathComponent:@"windows.bin"].fileSystemRepresentation, "wb") : NULL;
        if (!groups || (writeWindows && !windows)) return fail(@"Cannot write the decoded groups.");
        NSUInteger exported = 0, failed = 0, timesChecked = 0, timesAgreed = 0, coarsened = 0, prunedGroups = 0, wrongBinary = 0;
        NSUInteger fromEvents = 0;
        NSMutableSet<NSNumber *> *coresWithoutEvents = [NSMutableSet set];
        NSMutableDictionary<NSNumber *, NSMutableArray<NSNumber *> *> *coreCounts = [NSMutableDictionary dictionary];  // core -> [selected, decoded]
        uint64_t windowsWritten = 0;
        const uint32_t timedStyle = 1;
        for (NSNumber *pick in selected) {
            @autoreleasepool {
                GroupFacts facts = all[pick.unsignedLongLongValue];
                packetCount = runCount = spanCount = 0;
                NSNumber *coreKey = @(facts.core);
                if (!coreCounts[coreKey]) coreCounts[coreKey] = [@[ @0, @0 ] mutableCopy];
                coreCounts[coreKey][0] = @(coreCounts[coreKey][0].unsignedIntValue + 1);
                id history = [[tapped alloc] initWithTraceData:trace style:timedStyle options:0 delegate:delegate];
                if (![history generateCliqueIndex:facts.group uscIndex:facts.core] || !packetCount) { failed++; continue; }
                id root = [history nodeForStyle:timedStyle];
                NSArray *top = [root respondsToSelector:@selector(children)] ? [root children] : nil;
                id first = top.firstObject;
                if (![first respondsToSelector:@selector(children)] || ![first children].count) { failed++; continue; }

                uint64_t begin = facts.ok ? facts.begin : packets[0].ts;
                uint64_t end = facts.ok ? facts.end : packets[packetCount - 1].next;
                if (end < packets[packetCount - 1].ts) end = packets[packetCount - 1].next;
                if (facts.ok) {
                    timesChecked++;
                    if (facts.begin <= packets[0].ts && facts.end >= packets[packetCount - 1].ts) timesAgreed++;
                }
                // A group must start at its entry PC; otherwise Xcode returned another shader's binary.
                BOOL entryMatches = YES;
                if (runCount) {
                    @try { entryMatches = [binaryObjects[@(runs[0].binary)] addressForInstructionAtIndex:runs[0].start] == facts.pc; }
                    @catch (NSException *exception) { entryMatches = NO; }
                }
                wrongBinary += !entryMatches;
                BOOL timed = NO;
                if (useEvents && haveFacts) {
                    size_t first = coreFirst[facts.core];
                    if (loadCore(facts.core, all + first, (uint32_t)(coreFirst[facts.core + 1] - first))) timed = retime(&facts, &end);
                    else [coresWithoutEvents addObject:coreKey];
                }
                fromEvents += timed;
                double retire = 0, tail = 0;
                aggregate(begin, end, timed ? leadReason : NULL, &retire, &tail);
                size_t exactSegments = segmentCount;
                BOOL coarse = coarsen(begin, end, (size_t)laneSegments);
                coarsened += coarse;

                collectSpans(root, 0);
                if (timed) moveSpans(begin, end);
                size_t spansTotal = pruneSpans((size_t)maxSpans);
                prunedGroups += spansTotal > spanCount;

                NSMutableArray *lane = [NSMutableArray arrayWithCapacity:segmentCount];
                for (size_t i = 0; i < segmentCount; i++) {
                    Segment *s = &segments[i];
                    if (s->end <= s->start) continue;
                    [lane addObject:@[ @(s->start), @(s->end), @((uint64_t)(s->retire + 0.5)), @(s->instructions), @(s->windows),
                                       optional(s->topBinary), optional(s->topInstruction),
                                       optional(s->nextBinary), optional(s->nextInstruction),
                                       s->cause == NO_REASON ? (id)NSNull.null : @(s->cause) ]];
                }
                NSMutableArray *spanRows = [NSMutableArray arrayWithCapacity:spanCount];
                for (size_t i = 0; i < spanCount; i++) {
                    [spanRows addObject:@[ @(spans[i].start), @(spans[i].end), @(spans[i].depth), @(spans[i].label) ]];
                }
                NSMutableDictionary *instructions = [NSMutableDictionary dictionary];
                uint64_t retired = 0;
                for (int t = 0; t < tallyCount; t++) {
                    NSNumber *binaryKey = @(tallies[t].binary);
                    if (!seenInstructions[binaryKey]) seenInstructions[binaryKey] = [NSMutableDictionary dictionary];
                    NSMutableArray *rows = [NSMutableArray array];
                    for (uint64_t k = 0; k < tallies[t].size; k++) {
                        if (!tallies[t].hits[k] && tallies[t].blocked[k] == 0) continue;
                        retired += tallies[t].hits[k];
                        [rows addObject:@[ @(k), @(tallies[t].hits[k]), @(tallies[t].retire[k]), @(tallies[t].blocked[k]) ]];
                        NSNumber *instructionKey = @(k);
                        if (!seenInstructions[binaryKey][instructionKey]) {
                            seenInstructions[binaryKey][instructionKey] = instructionFacts(binaryObjects[binaryKey], (uint32_t)k);
                        }
                    }
                    instructions[binaryKey.stringValue] = rows;
                }
                NSMutableDictionary *line = [@{
                    @"core": @(facts.core), @"group": @(facts.group), @"pc": @(facts.pc), @"begin": @(begin), @"end": @(end),
                    @"instructions_retired": @(retired), @"windows": @(packetCount), @"retire_ns": @(retire),
                    @"blocked_after_last_ns": @(tail), @"lane": lane, @"lane_exact": @(!coarse), @"lane_segments_exact": @(exactSegments),
                    @"spans": spanRows, @"spans_total": @(spansTotal), @"instructions": instructions,
                    @"entry_matches_binary": @(entryMatches), @"times_from_raw_events": @(timed),
                } mutableCopy];
                if (timed) {  // reason, last instruction before (binary, index), first after (binary, index), count, ns
                    NSMutableArray *stalls = [NSMutableArray arrayWithCapacity:sites.count];
                    for (NSString *key in sites) {
                        NSArray<NSString *> *parts = [key componentsSeparatedByString:@" "];
                        BOOL known = parts[1].intValue >= 0;
                        [stalls addObject:@[ @(parts[0].intValue), known ? @(parts[1].intValue) : (id)NSNull.null,
                                             known ? @(parts[2].intValue) : (id)NSNull.null, @(parts[3].longLongValue),
                                             @(parts[4].longLongValue), sites[key][0], sites[key][1] ]];
                    }
                    NSMutableArray *advances = [NSMutableArray arrayWithCapacity:REASONS];
                    for (int k = 0; k < REASONS; k++) [advances addObject:@(reasonCounts[k])];
                    line[@"stalls"] = stalls;
                    line[@"advances_by_reason"] = advances;
                }
                Position p;
                if (positionsValid && facts.position != NONE && positionAt(facts.position, &p)) {
                    line[@"threadgroup"] = @[ @(p.x), @(p.y), @(p.z) ];
                    line[@"threadgroup_size"] = @[ @(p.size[0]), @(p.size[1]), @(p.size[2]) ];
                    line[@"simdgroup"] = @(p.simdgroup);
                    line[@"dispatch"] = @(dispatchOf[pick.unsignedLongLongValue]);
                }
                if (windows) {  // per window: timestamp u64, length u32, instructions u32, pattern u32
                    line[@"windows_offset"] = @(windowsWritten);
                    for (size_t w = 0; w < packetCount; w++) {
                        size_t from = packets[w].firstRun, stop = w + 1 < packetCount ? packets[w + 1].firstRun : runCount;
                        NSData *key = [NSData dataWithBytes:runs + from length:(stop - from) * sizeof(Run)];
                        NSNumber *pattern = patternIndex[key];
                        if (!pattern) {
                            pattern = @(patterns.count);
                            patternIndex[key] = pattern;
                            NSMutableArray *row = [NSMutableArray array];
                            for (size_t r = from; r < stop; r++) {
                                [row addObject:@(runs[r].start)]; [row addObject:@(runs[r].length)];
                                [row addObject:@(runs[r].hits)]; [row addObject:@(runs[r].binary)];
                            }
                            [patterns addObject:row];
                        }
                        uint64_t ts = packets[w].ts;
                        uint32_t rest[3] = { (uint32_t)(packets[w].next - packets[w].ts), packets[w].count, pattern.unsignedIntValue };
                        fwrite(&ts, 8, 1, windows); fwrite(rest, 4, 3, windows);
                    }
                    windowsWritten += packetCount;
                }
                NSData *data = [NSJSONSerialization dataWithJSONObject:line options:0 error:NULL];
                if (!data) { failed++; continue; }
                fwrite(data.bytes, 1, data.length, groups); fputc('\n', groups);
                coreCounts[coreKey][1] = @(coreCounts[coreKey][1].unsignedIntValue + 1);
                exported++;
            }
        }
        fclose(groups);
        if (windows) fclose(windows);
        NSMutableArray<NSString *> *reasonNames = [NSMutableArray array];
        if (useEvents) {
            for (uint32_t k = 0; k < REASONS; k++) {
                const char *name = raw.reasonName(k);
                [reasonNames addObject:name && *name ? @(name) : [NSString stringWithFormat:@"reason %u", k]];
            }
            unloadCore();
        }
        if (!exported) return fail(@"Xcode decoded no SIMD-group histories for the selection.");
        // keep the table only if its times bracket every decoded group's trace
        BOOL tableTrusted = haveFacts && timesChecked && timesAgreed == timesChecked;
        if (!tableTrusted) [NSFileManager.defaultManager removeItemAtPath:tablePath error:NULL];

        NSMutableDictionary *binaryOut = [NSMutableDictionary dictionary];
        for (NSNumber *binaryIndex in seenInstructions) {
            NSMutableDictionary *entry = [debugTables(binaryObjects[binaryIndex]) mutableCopy];
            NSMutableDictionary *instructions = [NSMutableDictionary dictionary];
            for (NSNumber *instruction in seenInstructions[binaryIndex]) instructions[instruction.stringValue] = seenInstructions[binaryIndex][instruction];
            entry[@"instructions"] = instructions;
            binaryOut[binaryIndex.stringValue] = entry;
        }
        NSMutableArray *coverage = [NSMutableArray array];
        NSUInteger coresWithGroups = 0, coresDecoded = 0;
        for (NSDictionary *core in coreFacts) {
            NSArray<NSNumber *> *counts = coreCounts[core[@"core"]];
            BOOL has = [core[@"groups"] unsignedLongLongValue] > 0, decoded = counts && counts[1].unsignedIntValue > 0;
            coresWithGroups += has; coresDecoded += decoded;
            [coverage addObject:@{ @"core": core[@"core"], @"groups": core[@"groups"], @"sampled": counts ? counts[0] : @0,
                                   @"decoded": counts ? counts[1] : @0 }];
        }
        NSMutableDictionary *shaders = [NSMutableDictionary dictionary];
        for (NSNumber *pc in groupsPerShader) shaders[[NSString stringWithFormat:@"0x%llx", pc.unsignedLongLongValue]] = groupsPerShader[pc];
        NSDictionary *summary = @{
            @"timestamp_begin": @([trace timestampBegin]), @"timestamp_end": @([trace timestampEnd]), @"gpu_time": @([trace gpuTime]),
            @"profiled_state": @([trace profiledState]), @"consistent_state_achieved": @([trace consistentStateAchieved]),
            @"cores": coverage, @"cores_with_groups": @(coresWithGroups), @"cores_with_decoded_groups": @(coresDecoded),
            @"groups_decoded_against_another_binary": @(wrongBinary),
            @"groups_total": @(allCount), @"groups_selected": @(selected.count),
            @"groups_exported": @(exported), @"groups_failed": @(failed), @"groups_per_shader_pc": shaders,
            @"group_table": @(writeTable && tableTrusted),
            @"group_table_record": @"<IIQQQIIIIIII: core, group, begin, end, entry_pc, instructions, valid, threadgroup x, y, z, simdgroup, dispatch (0xffffffff: unknown)",
            @"threadgroups": @{ @"from_xcode": @(positionsValid), @"problem": positionProblem ?: @"", @"count": @(threadgroups.count),
                                @"positions": @(positionCount), @"sizes": threadgroupSizes.allObjects,
                                @"dispatches": @(dispatchNumbers.count) },
            @"lane_segments": @(laneSegments), @"groups_with_coarsened_lane": @(coarsened),
            @"max_spans": @(maxSpans), @"groups_with_pruned_spans": @(prunedGroups), @"markers": markerText ?: @"",
            @"raw_windows": @(writeWindows), @"raw_windows_record": @"<QIII: timestamp, window length, instructions, pattern",
            @"events": @{ @"groups_timed_from_raw_events": @(fromEvents), @"groups_timed_by_xcode": @(exported - fromEvents),
                          @"problem": raw.problem ?: @"", @"pulse_cycles": @(raw.pulse),
                          @"cores_without_raw_events": [coresWithoutEvents.allObjects sortedArrayUsingSelector:@selector(compare:)],
                          @"reasons": reasonNames, @"deactivating_reasons": @[ @2, @3, @4, @5, @6, @7, @8, @9 ] },
        };
        if (!writeJSON(summary, [directory stringByAppendingPathComponent:@"trace.json"]) ||
            !writeJSON(binaryOut, [directory stringByAppendingPathComponent:@"binaries.json"]) ||
            !writeJSON(labels, [directory stringByAppendingPathComponent:@"labels.json"]) ||
            !writeJSON(timelineCounters(trace), [directory stringByAppendingPathComponent:@"counters.json"]) ||
            (writeWindows && !writeJSON(patterns, [directory stringByAppendingPathComponent:@"patterns.json"]))) {
            return fail(@"Cannot write the decoded summary.");
        }
        fprintf(stderr, "Decoded %lu of %lu sampled SIMD groups (%zu traced on %lu cores; threadgroups %s; %lu timed from raw events).\n",
                (unsigned long)exported, (unsigned long)selected.count, allCount, (unsigned long)cores.count,
                positionsValid ? "from Xcode" : "unavailable", (unsigned long)fromEvents);
        return 0;
    }
}
