CALL apoc.load.jsonParams(
  $serviceUrl,
  {`Content-Type`: 'application/json'},
  apoc.convert.toJson({
    query: $queryVariant,
    sf: $sf,
    param_index: $paramIndex,
    mode: $mode,
    config: $config
  })
) YIELD value
RETURN value AS value
