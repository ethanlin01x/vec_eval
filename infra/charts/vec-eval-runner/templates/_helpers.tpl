{{- define "vec-eval-runner.name" -}}
vec-eval-runner
{{- end -}}

{{- define "vec-eval-runner.labels" -}}
app.kubernetes.io/name: {{ include "vec-eval-runner.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/part-of: vec-eval
vec-eval/role: runner
{{- end -}}
