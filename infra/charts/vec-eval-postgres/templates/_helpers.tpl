{{- define "vec-eval-postgres.name" -}}
vec-eval-postgres
{{- end -}}

{{- define "vec-eval-postgres.labels" -}}
app.kubernetes.io/name: {{ include "vec-eval-postgres.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/part-of: vec-eval
vec-eval/role: db
{{- end -}}

{{- define "vec-eval-postgres.selectorLabels" -}}
app.kubernetes.io/name: {{ include "vec-eval-postgres.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}
