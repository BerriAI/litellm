#!/usr/bin/env bash
# forms.sh: config-form matrix, 1 worker per side, three scenarios each
cd ~/rig-lpr93b || exit 1
export RIG_ONLY=chat_basic,chat_stream_plain,pt_header_body
run () { local v=$1 leg=$2 mode=$3; shift 3; bash leg.sh $v 1 main $leg $mode "$@" > logs/leg-$leg.out 2>&1; echo "$leg done"; }
run yaml-string L3-yaml-string set
run yaml-null L3-yaml-null set
run yaml-int L3-yaml-int set
run yaml-bad-entries L3-yaml-bad set
run unset L3-env-only set 'LITELLM_OTEL_SERVER_SPAN_METADATA_KEYS=spend_logs_metadata.caller_tag,spend_logs_metadata.gr_detail.rule,spend_logs_metadata.dot\.key'
run yaml-wins L3-yaml-wins set 'LITELLM_OTEL_SERVER_SPAN_METADATA_KEYS=spend_logs_metadata.caller_tag'
export RIG_ONLY=chat_basic,chat_stream_plain,chat_stream_end,messages_stream,responses_stream,pt_header_body,pt_stream
run noguard L3-noguard set
export RIG_ONLY=chat_basic,chat_stream_plain,chat_block
run v1 L3-v1 unset 'LITELLM_OTEL_SERVER_SPAN_METADATA_KEYS=spend_logs_metadata.caller_tag'
run baggage-collide L3-baggage set
export RIG_JAEGER=1
run phoenix-env L3-phoenix-env set 'LITELLM_OTEL_SERVER_SPAN_METADATA_KEYS=spend_logs_metadata.caller_tag,spend_logs_metadata.gr_decision'
run phoenix-yaml L3-phoenix-yaml set
run phoenix-otel-yaml L3-phoenix-otel-yaml set
echo FORMS_DONE
