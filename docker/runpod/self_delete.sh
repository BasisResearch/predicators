#!/bin/bash
# Delete this pod with the pod's own Runpod key, for a pod that was started by
# hand in the console: there, no launcher API key can end it.
#
# Runpod puts RUNPOD_POD_ID and a pod-scoped RUNPOD_API_KEY in the environment
# of the container's main process; read them from there, as root.
set -u
read_var() { tr '\0' '\n' < /proc/1/environ | sed -n "s/^$1=//p" | head -1; }
id=$(read_var RUNPOD_POD_ID)
key=$(read_var RUNPOD_API_KEY)
if [ -z "$id" ] || [ -z "$key" ]; then
  echo "self-delete: no pod id or pod key in this container"
  exit 2
fi
code=$(curl -s -o /tmp/self_delete.out -w '%{http_code}' -m 60 -X DELETE \
  -H "Authorization: Bearer $key" "https://api.runpod.io/v2/pods/$id")
if [ "${code:0:1}" = 2 ]; then
  echo "self-delete: REST answered $code"
  exit 0
fi
echo "self-delete: REST answered $code: $(head -c 300 /tmp/self_delete.out)"
# The older GraphQL API, in case the pod key may only use that one.
body="{\"query\":\"mutation { podTerminate(input: {podId: \\\"$id\\\"}) }\"}"
out=$(curl -s -m 60 -X POST -H "Content-Type: application/json" \
  -H "Authorization: Bearer $key" -d "$body" https://api.runpod.io/graphql)
echo "self-delete: GraphQL answered: ${out:0:300}"
# Success names the mutation with a null result and has no error field.
case "$out" in
  *'"error'*) exit 1 ;;
  *'"podTerminate"'*) exit 0 ;;
esac
exit 1
