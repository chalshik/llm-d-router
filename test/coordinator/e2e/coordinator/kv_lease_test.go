/*
Copyright 2026 The llm-d Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package coordinate2e

import (
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/google/uuid"
	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

const (
	// kvLeasePrefillTime is how long the one prefill worker takes per request. It
	// runs one request at a time, so a burst of kvLeaseBurst requests saturates
	// prefill for about kvLeaseBurst*kvLeasePrefillTime and then drains.
	kvLeasePrefillTime = time.Second
	kvLeaseBurst       = 24
	// kvLeaseBaseline is the number of requests sent one at a time, without
	// prefill saturation, before the burst.
	kvLeaseBaseline = 3

	// kvLeaseShort is longer than an unsaturated prefill-to-decode handoff and
	// shorter than the prefill backlog of the burst. kvLeaseLong is longer than
	// the whole burst.
	kvLeaseShort = 5 * time.Second
	kvLeaseLong  = 60 * time.Second

	// accessLogTimeout bounds the wait for Envoy to flush its access log.
	accessLogTimeout = 20 * time.Second
)

// Each spec sends requests whose expected text is known, because the decode
// worker echoes the prompt, and expects every one of them to be answered with
// that text while the prefill pool is saturated and the decode pool is idle.
var _ = ginkgo.Describe("Coordinator KV lease under prefill saturation", func() {
	for _, tc := range []struct {
		name   string
		lease  time.Duration
		policy string
	}{
		{name: "the prefill worker has no KV lease"},
		{name: "the KV lease is longer than the prefill backlog", lease: kvLeaseLong, policy: "fail"},
		{name: "the KV lease is shorter than the prefill backlog and a late decode fails", lease: kvLeaseShort, policy: "fail"},
		{name: "the KV lease is shorter than the prefill backlog and a late decode returns other text", lease: kvLeaseShort, policy: "corrupt"},
	} {
		decorators := []any{ginkgo.Ordered}
		// The specs need one EPP that admits both calls, and Envoy's access log.
		if threeEPP || gatewayKind != gatewayEnvoy || (tc.lease > 0 && !kvLeaseSpecs) {
			decorators = append(decorators, ginkgo.Pending)
		}
		ginkgo.When(tc.name, append(decorators, testWrapper(func() {
			ginkgo.It("answers every request with its own text", func() {
				runKVLeaseBurst(tc.lease, tc.policy)
			})
		}))...)
	}
})

// kvLeaseOutcome classifies the client's answer to one request.
type kvLeaseOutcome string

const (
	outcomeOK         kvLeaseOutcome = "ok"
	outcomeMismatched kvLeaseOutcome = "mismatched"
	// outcomeQueueRejected is a 429: flow control rejected a call, so the
	// request says nothing about the lease.
	outcomeQueueRejected kvLeaseOutcome = "queue_rejected"
	outcomeErrored       kvLeaseOutcome = "errored"
)

type kvLeaseResult struct {
	id      string
	outcome kvLeaseOutcome
	detail  string
}

// runKVLeaseBurst deploys the topology with flow control on and the given lease
// on the workers, sends the baseline and the burst, reports the outcome counts,
// and asserts that every request got its own text.
func runKVLeaseBurst(lease time.Duration, policy string) {
	nsName := getNamespace()

	prefillArgs := []string{testutils.VLLMStrictArg, "--max-num-seqs=1",
		"--time-to-first-token=" + kvLeasePrefillTime.String()}
	decodeArgs := []string{testutils.VLLMStrictArg, "--max-num-seqs=" + strconv.Itoa(kvLeaseBurst)}
	setting := "none"
	if lease > 0 {
		prefillArgs = append(prefillArgs, "--kv-lease-duration="+lease.String())
		decodeArgs = append(decodeArgs, "--kv-lease-expired-policy="+policy)
		setting = fmt.Sprintf("%s policy=%s", lease, policy)
	}

	createInferencePool(nsName, true)
	expectPoolExists()
	workloads := createOneEndPointPicker(nsName, roleEPP{eppName: eppName, poolName: poolNameBase, config: eppConfigFlowControl})
	workloads = append(workloads, createModelServers(nsName, 1, 1, 1, map[string]string{
		"${VLLM_SIM_MODE}":     "echo",
		"${VLLM_EXTRA_ARGS_P}": testutils.VLLMExtraArgs(prefillArgs...),
		"${VLLM_EXTRA_ARGS_D}": testutils.VLLMExtraArgs(decodeArgs...),
	})...)
	workloads = append(workloads, createCoordinator(nsName, coordinatorConfigNIXL)...)
	podsInDeploymentsReady(nsName, workloads)
	waitForPhaseRoutesReady()
	waitForCoordinatorReady()

	ginkgo.By("Sending requests one at a time")
	baseline := make([]kvLeaseResult, kvLeaseBaseline)
	for i := range baseline {
		baseline[i] = sendEchoRequest(fmt.Sprintf("baseline request %d", i))
	}

	ginkgo.By("Sending a burst that saturates prefill")
	burst := make([]kvLeaseResult, kvLeaseBurst)
	var wg sync.WaitGroup
	for i := range burst {
		wg.Go(func() {
			burst[i] = sendEchoRequest(fmt.Sprintf("burst request %d", i))
		})
	}
	wg.Wait()

	prefillLegs, decodeLegs := legDurations(nsName, slices.Concat(baseline, burst))
	leasedDecodes := countLeasedDecodes(fetchCoordinatorLogs(nsName))
	report := fmt.Sprintf("lease=%s decode calls with a lease expiry=%d\nbaseline: %s\nbaseline decode legs: %s\n"+
		"burst: %s\nburst prefill legs: %s\nburst decode legs: %s",
		setting, leasedDecodes, summarizeOutcomes(baseline), summarizeLegs(baseline, decodeLegs),
		summarizeOutcomes(burst), summarizeLegs(burst, prefillLegs), summarizeLegs(burst, decodeLegs))
	ginkgo.AddReportEntry("KV lease results", report, ginkgo.ReportEntryVisibilityAlways)

	// A decode call without the expiry is served as if it had no lease.
	if lease > 0 {
		gomega.Expect(leasedDecodes).To(gomega.Equal(kvLeaseBaseline+kvLeaseBurst),
			"every decode call must carry the expiry of its KV lease\n%s", report)
	}
	gomega.Expect(countOutcomes(baseline)).To(gomega.Equal(map[kvLeaseOutcome]int{outcomeOK: kvLeaseBaseline}),
		"without prefill saturation every request must be answered with its own text\n%s", report)
	// Holds whether or not decode calls are held, so a burst that did not
	// saturate prefill for longer than the lease cannot pass.
	gomega.Expect(slices.Max(append(slices.Collect(maps.Values(prefillLegs)), 0))).To(gomega.BeNumerically(">", kvLeaseShort),
		"the burst did not saturate prefill for longer than %s\n%s", kvLeaseShort, report)
	gomega.Expect(countOutcomes(burst)).To(gomega.Equal(map[kvLeaseOutcome]int{outcomeOK: kvLeaseBurst}),
		"decode calls must not wait behind prefill saturation past the KV lease\n%s", report)
}

// sendEchoRequest posts a chat completion with the given prompt and compares
// the answer with it. It makes no assertion, so it can run in a goroutine.
func sendEchoRequest(prompt string) kvLeaseResult {
	res := kvLeaseResult{id: uuid.NewString(), outcome: outcomeErrored}
	req, err := http.NewRequest(http.MethodPost, gatewayBaseURL()+reqcommon.PathChatCompletions, strings.NewReader(
		fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":%q}]}`, modelName, prompt)))
	if err != nil {
		res.detail = err.Error()
		return res
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Request-Id", res.id)

	resp, err := (&http.Client{Timeout: requestTimeout}).Do(req)
	if err != nil {
		res.detail = err.Error()
		return res
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	res.detail = fmt.Sprintf("status %d: %s", resp.StatusCode, raw)
	if err != nil {
		res.detail += ": " + err.Error()
		return res
	}
	if resp.StatusCode != http.StatusOK {
		if resp.StatusCode == http.StatusTooManyRequests {
			res.outcome = outcomeQueueRejected
		}
		return res
	}

	var body struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(raw, &body); err != nil || len(body.Choices) != 1 {
		return res
	}
	if got := body.Choices[0].Message.Content; got != prompt {
		res.outcome = outcomeMismatched
		res.detail = fmt.Sprintf("got %q, want %q", got, prompt)
		return res
	}
	res.outcome = outcomeOK
	return res
}

// legDurations returns, by request id, how long the prefill and decode calls of
// results took at the gateway, from its access log. The decode worker answers at
// once, so a decode call's duration is the time flow control held it. A call
// that is not in the log within accessLogTimeout is left out.
func legDurations(nsName string, results []kvLeaseResult) (prefill, decode map[string]time.Duration) {
	ids := make(map[string]bool, len(results))
	for _, r := range results {
		ids[r.id] = true
	}
	for deadline := time.Now().Add(accessLogTimeout); ; time.Sleep(time.Second) {
		prefill, decode = map[string]time.Duration{}, map[string]time.Duration{}
		legs := map[string]map[string]time.Duration{gateway.PhasePrefill: prefill, gateway.PhaseDecode: decode}
		for _, line := range strings.Split(fetchDeploymentLogs(nsName, "envoy", "envoy"), "\n") {
			fields := map[string]string{}
			for _, tok := range strings.Fields(line) {
				if k, v, ok := strings.Cut(tok, "="); ok {
					fields[k] = v
				}
			}
			leg := legs[fields["epp-profile"]]
			ms, err := strconv.Atoi(fields["dur"])
			// Envoy also logs a call that is still in flight, with code 0.
			if leg == nil || !ids[fields["id"]] || fields["code"] == "0" || err != nil {
				continue
			}
			leg[fields["id"]] = max(leg[fields["id"]], time.Duration(ms)*time.Millisecond)
		}
		if (len(prefill) == len(ids) && len(decode) == len(ids)) || time.Now().After(deadline) {
			return prefill, decode
		}
	}
}

// countLeasedDecodes returns how many decode calls the Coordinator sent with the
// simulator's lease expiry in kv_transfer_params.
func countLeasedDecodes(logs string) int {
	count := 0
	for _, line := range strings.Split(logs, "\n") {
		if logHasLine(line, `"body":"preparing decode kv params"`, `"remote_blocks_expiry_unix_ms"`) {
			count++
		}
	}
	return count
}

func countOutcomes(results []kvLeaseResult) map[kvLeaseOutcome]int {
	counts := map[kvLeaseOutcome]int{}
	for _, r := range results {
		counts[r.outcome]++
	}
	return counts
}

// summarizeOutcomes formats the count of each outcome, with the detail of the
// first request of each outcome other than ok.
func summarizeOutcomes(results []kvLeaseResult) string {
	counts := countOutcomes(results)
	var out strings.Builder
	fmt.Fprintf(&out, "sent=%d", len(results))
	for _, o := range []kvLeaseOutcome{outcomeOK, outcomeMismatched, outcomeErrored, outcomeQueueRejected} {
		fmt.Fprintf(&out, " %s=%d", o, counts[o])
	}
	for _, o := range []kvLeaseOutcome{outcomeMismatched, outcomeErrored, outcomeQueueRejected} {
		if i := slices.IndexFunc(results, func(r kvLeaseResult) bool { return r.outcome == o }); i >= 0 {
			fmt.Fprintf(&out, "\n  first %s: %s", o, results[i].detail)
		}
	}
	return out.String()
}

// summarizeLegs formats the sorted leg durations of each outcome.
func summarizeLegs(results []kvLeaseResult, legs map[string]time.Duration) string {
	byOutcome := map[kvLeaseOutcome][]time.Duration{}
	seen := 0
	for _, r := range results {
		if d, ok := legs[r.id]; ok {
			seen++
			byOutcome[r.outcome] = append(byOutcome[r.outcome], d)
		}
	}
	var out strings.Builder
	fmt.Fprintf(&out, "seen=%d", seen)
	for _, o := range []kvLeaseOutcome{outcomeOK, outcomeMismatched, outcomeErrored, outcomeQueueRejected} {
		if durations := byOutcome[o]; len(durations) > 0 {
			slices.Sort(durations)
			fmt.Fprintf(&out, "\n  %s: %v", o, durations)
		}
	}
	return out.String()
}
