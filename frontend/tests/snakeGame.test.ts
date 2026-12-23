import assert from 'node:assert/strict'
import test from 'node:test'

import {
  applyHeadDirection,
  createInitialSnakeState,
  DEFAULT_SNAKE_GRID_SIZE,
  DEFAULT_SNAKE_TARGET_SCORE,
  isOppositeDirection,
  spawnApple,
  stepSnakeState,
} from '../src/lib/snakeGame.ts'

test('initializes 16x16 board with 3 segments, score 0/10, and unoccupied apple', () => {
  const s = createInitialSnakeState()
  assert.equal(s.gridSize, DEFAULT_SNAKE_GRID_SIZE)
  assert.equal(DEFAULT_SNAKE_TARGET_SCORE, 10)
  assert.equal(s.targetScore, DEFAULT_SNAKE_TARGET_SCORE)
  assert.equal(s.snake.length, 3)
  assert.equal(s.score, 0)
  assert.equal(s.status, 'idle')
  assert.ok(s.apple !== null)
  assert.equal(
    s.snake.some((seg) => seg.x === s.apple!.x && seg.y === s.apple!.y),
    false,
  )
})

test('prevents immediate 180-degree reverse direction and ignores NEUTRAL/UNAVAILABLE', () => {
  assert.equal(isOppositeDirection('RIGHT', 'LEFT'), true)
  assert.equal(isOppositeDirection('UP', 'DOWN'), true)
  assert.equal(isOppositeDirection('UP', 'LEFT'), false)

  const playing = { ...createInitialSnakeState(), status: 'playing' as const }
  assert.equal(applyHeadDirection(playing, 'LEFT').pendingDirection, 'RIGHT')
  assert.equal(applyHeadDirection(playing, 'NEUTRAL').pendingDirection, 'RIGHT')
  assert.equal(applyHeadDirection(playing, 'UNAVAILABLE').pendingDirection, 'RIGHT')
  assert.equal(applyHeadDirection(playing, 'UP').pendingDirection, 'UP')
})

test('wraps seamlessly across horizontal and vertical boundaries', () => {
  const rightEdge = {
    ...createInitialSnakeState(16, 5),
    status: 'playing' as const,
    snake: [
      { x: 15, y: 4 },
      { x: 14, y: 4 },
      { x: 13, y: 4 },
    ],
    apple: { x: 0, y: 0 },
    direction: 'RIGHT' as const,
    pendingDirection: 'RIGHT' as const,
  }
  const wrappedRight = stepSnakeState(rightEdge)
  assert.deepEqual(wrappedRight.snake[0], { x: 0, y: 4 })

  const topEdge = {
    ...rightEdge,
    snake: [
      { x: 5, y: 0 },
      { x: 5, y: 1 },
      { x: 5, y: 2 },
    ],
    direction: 'UP' as const,
    pendingDirection: 'UP' as const,
  }
  const wrappedUp = stepSnakeState(topEdge)
  assert.deepEqual(wrappedUp.snake[0], { x: 5, y: 15 })
})

test('grows snake, increments score, spawns apple, and completes at 10 points', () => {
  let state = {
    ...createInitialSnakeState(16, DEFAULT_SNAKE_TARGET_SCORE),
    status: 'playing' as const,
    snake: [
      { x: 5, y: 5 },
      { x: 4, y: 5 },
      { x: 3, y: 5 },
    ],
    apple: { x: 6, y: 5 },
    direction: 'RIGHT' as const,
    pendingDirection: 'RIGHT' as const,
  }

  for (let point = 1; point <= DEFAULT_SNAKE_TARGET_SCORE; point += 1) {
    state = stepSnakeState(state, () => 0.25)
    assert.equal(state.score, point)
    assert.equal(state.snake.length, 3 + point)
    if (point < DEFAULT_SNAKE_TARGET_SCORE) {
      assert.equal(state.status, 'playing')
      assert.ok(state.apple !== null)
      // Place next apple directly in front of snake head for deterministic completion check
      state = {
        ...state,
        apple: {
          x: (state.snake[0].x + 1) % state.gridSize,
          y: state.snake[0].y,
        },
      }
    } else {
      assert.equal(state.status, 'completed')
      assert.equal(state.apple, null)
    }
  }
})

test('detects self-collision as game_over and spawnApple skips snake cells', () => {
  const occupiedCheck = spawnApple(
    [
      { x: 0, y: 0 },
      { x: 1, y: 0 },
    ],
    2,
    () => 0.0,
  )
  assert.ok(occupiedCheck !== null)
  assert.equal(occupiedCheck!.y, 1)

  const loopSnake = {
    ...createInitialSnakeState(16, 5),
    status: 'playing' as const,
    snake: [
      { x: 5, y: 5 },
      { x: 6, y: 5 },
      { x: 6, y: 6 },
      { x: 5, y: 6 },
      { x: 4, y: 6 },
      { x: 4, y: 5 },
      { x: 3, y: 5 },
    ],
    apple: { x: 10, y: 10 },
    direction: 'UP' as const,
    pendingDirection: 'LEFT' as const,
  }
  const afterLeft = stepSnakeState(loopSnake)
  assert.equal(afterLeft.status, 'game_over')
})
