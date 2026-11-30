{{- define "litellm.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "litellm.fullname" -}}
{{- if .Values.fullnameOverride -}}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- $name := default .Chart.Name .Values.nameOverride -}}
{{- if contains $name .Release.Name -}}
{{- .Release.Name | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}
{{- end -}}

{{- define "litellm.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "litellm.selectorLabels" -}}
app.kubernetes.io/name: {{ include "litellm.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}

{{- define "litellm.labels" -}}
helm.sh/chart: {{ include "litellm.chart" . }}
{{ include "litellm.selectorLabels" . }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end -}}

{{- define "litellm.serviceAccountName" -}}
{{- if .Values.serviceAccount.create -}}
{{- default (include "litellm.fullname" .) .Values.serviceAccount.name -}}
{{- else -}}
{{- default "default" .Values.serviceAccount.name -}}
{{- end -}}
{{- end -}}

{{- define "litellm.image" -}}
{{- printf "%s@%s" (required "image.repository is required" .Values.image.repository) (required "image.digest is required, mutable tags are not accepted" .Values.image.digest) -}}
{{- end -}}

{{- define "litellm.seconds" -}}
{{- $value := toString . -}}
{{- if not (regexMatch "^[1-9][0-9]*[smh]$" $value) -}}
{{- fail (printf "duration %q must be a positive integer followed by s, m or h" $value) -}}
{{- end -}}
{{- $number := int (regexReplaceAll "[smh]$" $value "") -}}
{{- $unit := regexFind "[smh]$" $value -}}
{{- if eq $unit "s" -}}
{{- $number -}}
{{- else if eq $unit "m" -}}
{{- mul $number 60 -}}
{{- else -}}
{{- mul $number 3600 -}}
{{- end -}}
{{- end -}}

{{- define "litellm.minTerminationGrace" -}}
{{- $drain := 0 -}}
{{- if .Values.drain.enabled -}}
{{- $drain = int (include "litellm.seconds" .Values.server.drainTimeout) -}}
{{- end -}}
{{- $grace := int (include "litellm.seconds" .Values.server.shutdownGrace) -}}
{{- $close := int (include "litellm.seconds" .Values.postgres.closeTimeout) -}}
{{- add $drain (mul 2 $grace) 5 $close 5 -}}
{{- end -}}

{{- define "litellm.assertTerminationGrace" -}}
{{- $min := int (include "litellm.minTerminationGrace" .) -}}
{{- if lt (int .Values.terminationGracePeriodSeconds) $min -}}
{{- fail (printf "terminationGracePeriodSeconds %d is below the worst-case shutdown of %d seconds = drain %s (only when drain.enabled) + 2 x shutdownGrace %s + 5 + postgres.closeTimeout %s + 5" (int .Values.terminationGracePeriodSeconds) $min .Values.server.drainTimeout .Values.server.shutdownGrace .Values.postgres.closeTimeout) -}}
{{- end -}}
{{- end -}}

{{- define "litellm.assertStartupWindow" -}}
{{- $window := mul (int .Values.probes.startup.periodSeconds) (int .Values.probes.startup.failureThreshold) -}}
{{- if lt $window 120 -}}
{{- fail (printf "probes.startup allows %d seconds, the startup sequence needs at least 120 (periodSeconds x failureThreshold)" $window) -}}
{{- end -}}
{{- end -}}

{{- define "litellm.secretEnvs" -}}
{{- list (list "LITELLM_PG_URL" "pgUrl" true) (list "LITELLM_PG_LISTEN_URL" "pgListenUrl" true) (list "LITELLM_REDIS_URL" "redisUrl" true) (list "LITELLM_KEK_K1" "kek" true) (list "LITELLM_MASTER_KEY" "masterKey" false) (list "LITELLM_LICENSE" "license" false) (list "LITELLM_DRAIN_TOKEN" "drainToken" false) | toJson -}}
{{- end -}}

{{- define "litellm.env" -}}
{{- $root := . -}}
{{- range (include "litellm.secretEnvs" . | fromJsonArray) }}
{{- $name := index . 0 }}
{{- $ref := index $root.Values.secrets (index . 1) }}
{{- if index . 2 }}
{{- $_ := required (printf "secrets.%s.existingSecret is required" (index . 1)) $ref.existingSecret }}
{{- end }}
{{- if $ref.existingSecret }}
- name: {{ $name }}
  valueFrom:
    secretKeyRef:
      name: {{ $ref.existingSecret | quote }}
      key: {{ $ref.key | quote }}
{{- end }}
{{- end }}
{{- end -}}

{{- define "litellm.assertBootstrap" -}}
{{- $bootstrap := .Values.config.bootstrap -}}
{{- $port := int .Values.server.listenPort -}}
{{- if not (regexMatch (printf `(?m)^\s*listen\s*=\s*"[^"]*:%d"\s*$` $port) $bootstrap) -}}
{{- fail (printf "config.bootstrap must set [server] listen to a port equal to server.listenPort (%d)" $port) -}}
{{- end -}}
{{- if not (regexMatch (printf `(?m)^\s*shutdown_grace\s*=\s*"%s"\s*$` .Values.server.shutdownGrace) $bootstrap) -}}
{{- fail (printf "config.bootstrap must set [server] shutdown_grace to server.shutdownGrace (%s)" .Values.server.shutdownGrace) -}}
{{- end -}}
{{- if not (regexMatch (printf `(?m)^\s*drain_timeout\s*=\s*"%s"\s*$` .Values.server.drainTimeout) $bootstrap) -}}
{{- fail (printf "config.bootstrap must set [server] drain_timeout to server.drainTimeout (%s)" .Values.server.drainTimeout) -}}
{{- end -}}
{{- if not (regexMatch (printf `(?m)^\s*close_timeout\s*=\s*"%s"\s*$` .Values.postgres.closeTimeout) $bootstrap) -}}
{{- fail (printf "config.bootstrap must set [postgres.pools] close_timeout to postgres.closeTimeout (%s)" .Values.postgres.closeTimeout) -}}
{{- end -}}
{{- range (include "litellm.secretEnvs" . | fromJsonArray) -}}
{{- $ref := index $.Values.secrets (index . 1) -}}
{{- if and (contains (index . 0) $bootstrap) (not $ref.existingSecret) -}}
{{- fail (printf "config.bootstrap references %s, so secrets.%s.existingSecret must be set" (index . 0) (index . 1)) -}}
{{- end -}}
{{- end -}}
{{- if .Values.drain.enabled -}}
{{- if not (contains "secret://env/LITELLM_DRAIN_TOKEN" $bootstrap) -}}
{{- fail "drain.enabled needs config.bootstrap to set [server] drain_token = \"secret://env/LITELLM_DRAIN_TOKEN\"" -}}
{{- end -}}
{{- end -}}
{{- end -}}

{{- define "litellm.roles" -}}
{{- if eq .Values.role "split" -}}
["data-plane","admin"]
{{- else -}}
["all"]
{{- end -}}
{{- end -}}

{{- define "litellm.roleFullname" -}}
{{- if eq .role "all" -}}
{{- include "litellm.fullname" .root -}}
{{- else -}}
{{- printf "%s-%s" (include "litellm.fullname" .root | trunc (int (sub 62 (len .role))) | trimSuffix "-") .role -}}
{{- end -}}
{{- end -}}

{{- define "litellm.roleSelectorLabels" -}}
{{ include "litellm.selectorLabels" .root }}
app.kubernetes.io/component: {{ .role }}
{{- end -}}

{{- define "litellm.roleLabels" -}}
{{ include "litellm.labels" .root }}
app.kubernetes.io/component: {{ .role }}
{{- end -}}
