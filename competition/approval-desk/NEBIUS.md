# How we used Nebius Token Factory

Fide used the hosted chat completions endpoint to investigate where a purchasing assistant loses evidence. These studies followed Inkling training. None of the returned text entered the adapter or its held evaluation.

| Study | Request count | Purpose |
| --- | ---: | --- |
| Pilot and paired prompts | 9 + 384 | Compare baseline and explicit citation instructions on the same 192 prompts |
| Four-model comparison | 2,304 | Check whether the prompt effect persists across models and evidence conditions |
| Decision-only comparison | 864 | Move citation assembly into software and check what happens to the decisions |
| Token limits | 216 | Compare two prompts at three limits over 36 cases |
| Total | 3,777 | Each call counted once |

The snippets below show the actual request lines. We omitted the credential loader, private logging, exception handling and batching. The authorization variable is supplied at runtime. These excerpts are for inspection only. The offline aggregate checkers do not contact the provider.

## Pilot and paired prompts

```python
con=http.client.HTTPSConnection('api.tokenfactory.nebius.com',timeout=90)
con.request('POST','/v1/chat/completions',body=encode(body),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
r=con.getresponse()
```

## Model comparison and decision-only runs

Both runners used these lines. The payload held a serialized chat completion request. The response had to identify the requested model and include usage.

```python
con=http.client.HTTPSConnection('api.tokenfactory.nebius.com',timeout=90)
con.request('POST','/v1/chat/completions',body=payload,headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
r=con.getresponse()
```

## Token limit study

The host was api.tokenfactory.nebius.com. We used the same JSON interface, varying the cap across 512, 1,024 and 2,048 tokens.

```python
con=http.client.HTTPSConnection(host,timeout=120)
con.request('POST','/v1/chat/completions',payload,{'Authorization':'Bearer '+key,'Content-Type':'application/json'})
response=con.getresponse()
```

[Decision and citation results](EVIDENCE.md) · [Token limit study](HOSTED-STUDY.md) · [Generation study](partner-results.json)
