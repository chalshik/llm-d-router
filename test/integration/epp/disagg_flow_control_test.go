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

package epp

import (
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	eppharness "github.com/llm-d/llm-d-router/test/framework/epp/harness"
)

const decodeProfile = "decode"

// disaggFlowControlConfig is the EPP of a Coordinator deployment with flow
// control on: the Coordinator sends the prefill and the decode call of one
// request as two calls, each selecting its profile by header. The short TTL
// ends a held call quickly.
const disaggFlowControlConfig = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
- flowControl
plugins:
  - type: openai-parser
  - type: header-profile-handler
  - type: prefill-filter
  - type: decode-filter
  - name: queue-scorer
    type: endpoint-attribute-scorer
    parameters:
      attributeKey: WaitingQueueSize
      algorithm:
        type: linear_lower_is_better
        normalization:
          adaptiveRange: {}
  - type: max-score-picker
  - type: mock-metrics-source
requestHandler:
  parsers:
  - pluginRef: openai-parser
dataLayer:
  sources:
  - pluginRef: mock-metrics-source
schedulingProfiles:
  - name: prefill
    plugins:
    - pluginRef: prefill-filter
    - pluginRef: queue-scorer
    - pluginRef: max-score-picker
  - name: decode
    plugins:
    - pluginRef: decode-filter
    - pluginRef: queue-scorer
    - pluginRef: max-score-picker
flowControl:
  defaultRequestTTL: "1s"
`

// newSaturatedPrefillHarness starts the setupPDHarness pool with both prefill
// pods past the default utilization-detector queue threshold and both decode
// pods idle.
func newSaturatedPrefillHarness(t *testing.T) *eppharness.TestHarness {
	t.Helper()
	const saturatedQueue = 50
	h := setupPDHarness(t, disaggFlowControlConfig)

	// pod-0 and pod-1 are the prefill pods.
	queues := map[string]int{"pod-0": saturatedQueue, "pod-1": saturatedQueue, "pod-2": 0, "pod-3": 0}
	metrics := make(map[types.NamespacedName]*fwkdl.Metrics, len(queues))
	for pod, queue := range queues {
		metrics[types.NamespacedName{Namespace: h.Namespace, Name: pod + "-rank-0"}] = &fwkdl.Metrics{
			WaitingQueueSize: queue,
			ActiveModels:     map[string]int{modelMyModelTarget: 1},
			WaitingModels:    map[string]int{},
		}
	}
	h.SetPodMetrics(metrics)
	h.WaitForMetricsDelivery()
	require.Eventually(t, func() bool {
		for _, pod := range h.Datastore.PodList(datastore.AllPodsPredicate) {
			m := pod.GetMetrics()
			if m == nil || m.WaitingQueueSize != queues[pod.GetMetadata().Name] {
				return false
			}
		}
		return true
	}, 10*time.Second, 50*time.Millisecond, "pod metrics did not reach the saturated-prefill state")
	return h
}

// TestDisaggFlowControl_PrefillCallHeldWhilePrefillSaturated checks that the
// pool in newSaturatedPrefillHarness saturates flow control for prefill calls.
func TestDisaggFlowControl_PrefillCallHeldWhilePrefillSaturated(t *testing.T) {
	h := newSaturatedPrefillHarness(t)

	responses := streamRequests(t, h, newRoutedRequest(map[string]string{
		reqcommon.EPPProfileHeaderKey: prefillProfile,
	}), 1)
	require.NotNil(t, responses[0].GetImmediateResponse(), "a prefill call must wait for prefill capacity until its TTL ends")
}

// TestDisaggFlowControl_DecodeCallNotHeldByPrefillSaturation sends the decode
// call of a request whose prefill already ran. Decode pods are idle, so the call
// must be routed to one of them rather than queued behind prefill saturation:
// the prefill KV it reads is held only for the connector's lease.
func TestDisaggFlowControl_DecodeCallNotHeldByPrefillSaturation(t *testing.T) {
	h := newSaturatedPrefillHarness(t)

	start := time.Now()
	responses := streamRequests(t, h, newRoutedRequest(map[string]string{
		reqcommon.EPPProfileHeaderKey: decodeProfile,
	}), 1)
	if imm := responses[0].GetImmediateResponse(); imm != nil {
		t.Fatalf("the decode call was held for %v and answered %d while decode pods were idle: %s",
			time.Since(start), imm.GetStatus().GetCode(), imm.GetBody())
	}
	routed := headerValue(responses[0].GetRequestHeaders().GetResponse().GetHeaderMutation().GetSetHeaders(), metadata.DestinationEndpointKey)
	require.Contains(t, []string{pinDecodeEndpoint, "192.168.1.4:8000"}, routed)
}
