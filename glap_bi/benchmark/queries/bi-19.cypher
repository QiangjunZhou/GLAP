CALL apoc.load.jsonParams(
  $glapUrl,
  {`Content-Type`: 'application/json'},
  apoc.convert.toJson({
    query: $queryVariant,
    sf: $sf,
    param_index: $paramIndex,
    mode: $glapMode,
    config: $glapConfig
  })
) YIELD value
RETURN value AS value
