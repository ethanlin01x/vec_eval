{{- define "vec-eval-elasticsearch.name" -}}
vec-eval-elasticsearch
{{- end -}}

{{- define "vec-eval-elasticsearch.labels" -}}
app.kubernetes.io/name: {{ include "vec-eval-elasticsearch.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/part-of: vec-eval
vec-eval/role: db
{{- end -}}

{{- define "vec-eval-elasticsearch.selectorLabels" -}}
app.kubernetes.io/name: {{ include "vec-eval-elasticsearch.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}
