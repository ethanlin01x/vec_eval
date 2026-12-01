{{- define "vec-eval-mongodb.name" -}}
vec-eval-mongodb
{{- end -}}

{{- define "vec-eval-mongodb.labels" -}}
app.kubernetes.io/name: {{ include "vec-eval-mongodb.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/part-of: vec-eval
vec-eval/role: db
{{- end -}}

{{- define "vec-eval-mongodb.selectorLabels" -}}
app.kubernetes.io/name: {{ include "vec-eval-mongodb.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}
