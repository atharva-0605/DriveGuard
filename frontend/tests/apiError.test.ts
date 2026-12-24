import assert from 'node:assert/strict'
import test from 'node:test'

import { formatApiErrorDetail } from '../src/lib/apiError.ts'

test('formats FastAPI 422 validation error arrays into readable sentences instead of [object Object]', () => {
  const detail = [
    {
      type: 'string_too_short',
      loc: ['body', 'driver_identifier'],
      msg: 'String should have at least 1 character',
      input: '',
    },
    {
      type: 'string_pattern_mismatch',
      loc: ['body', 'driver_identifier'],
      msg: "String should match pattern '^[A-Za-z0-9_-]+$'",
      input: 'bad id!',
    },
    {
      type: 'string_too_short',
      loc: ['body', 'display_name'],
      msg: 'String should have at least 1 character',
      input: '',
    },
  ]

  const formatted = formatApiErrorDetail(detail, 422)
  assert.equal(formatted.includes('[object Object]'), false)
  assert.match(formatted, /Driver identifier cannot be empty\./)
  assert.match(formatted, /letters, numbers, underscores/)
  assert.match(formatted, /Display name cannot be empty\./)
})

test('preserves direct string error messages and handles fallback objects safely', () => {
  assert.equal(
    formatApiErrorDetail("Driver identifier '1' is already registered.", 409),
    "Driver identifier '1' is already registered.",
  )
  assert.equal(formatApiErrorDetail({ message: 'Custom domain error' }, 400), 'Custom domain error')
  assert.equal(formatApiErrorDetail(null, 500), 'Request failed (500)')
})
