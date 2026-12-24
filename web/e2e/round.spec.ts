import { readFileSync } from 'node:fs'
import AxeBuilder from '@axe-core/playwright'
import { type APIRequestContext, expect, type Page, test } from '@playwright/test'
import { ADMIN_TOKEN } from '../playwright.config.ts'

const API = 'http://localhost:8000'

interface Fact {
  text: string
  answers: string[]
}

const facts = (JSON.parse(readFileSync('../api/data/demo.json', 'utf-8')) as { questions: Fact[] })
  .questions

function rightAnswer(question: string): string {
  return facts.find((fact) => fact.text === question)!.answers[0]!
}

/** Someone else, answering through the API until there's nothing left for them. */
async function anotherPerson(request: APIRequestContext) {
  const headers = { 'x-browser-id': crypto.randomUUID() }
  for (;;) {
    const reply = await request.get(`${API}/next-question`, { headers })
    const { question } = (await reply.json()) as { question: { id: string; text: string } | null }
    if (!question) return
    const answer = await request.post(`${API}/answers`, {
      headers,
      data: { question_id: question.id, text: rightAnswer(question.text) },
    })
    expect(answer.ok()).toBe(true)
  }
}

async function checkAccessibility(page: Page) {
  const { violations } = await new AxeBuilder({ page }).analyze()
  expect(violations.map((v) => `${v.id}: ${v.nodes[0]?.html}`)).toEqual([])
}

test('people teach it, I approve the round, and the results show up', async ({ page, request }) => {
  await test.step('one person answers five questions', async () => {
    await page.goto('/')
    const heading = page.getByRole('heading', { level: 1 })
    const box = page.getByLabel('Your answer')
    await expect(box).toBeVisible()
    await checkAccessibility(page)

    await box.fill('www.example.com')
    await page.getByRole('button', { name: 'Teach', exact: true }).click()
    await expect(page.getByRole('alert')).toHaveText('No links or addresses, please.')

    for (let i = 0; i < 5; i++) {
      const question = (await heading.textContent())!
      await box.fill(rightAnswer(question))
      await page.getByRole('button', { name: 'Teach', exact: true }).click()
      await expect(heading).toHaveText(`You say ${rightAnswer(question)}.`)
      if (i === 0) await checkAccessibility(page)
      await page.getByRole('button', { name: i < 4 ? 'Next question' : "That's five" }).click()
      await expect(heading).not.toHaveText(`You say ${rightAnswer(question)}.`)
    }
    await expect(heading).toHaveText("That's five. Thank you!")
  })

  await test.step('two more people finish the round', async () => {
    await anotherPerson(request)
    await anotherPerson(request)
  })

  await test.step('I check the answers and start the training', async () => {
    await page.goto('/#admin')
    await page.getByLabel('Password').fill('wrong')
    await page.getByRole('button', { name: 'Go in' }).click()
    await expect(page.getByRole('alert')).toHaveText('Wrong password.')

    await page.getByLabel('Password').fill(ADMIN_TOKEN)
    await page.getByRole('button', { name: 'Go in' }).click()
    const train = page.getByRole('button', { name: /^Train on/ })
    await expect(train).toHaveCount(2)
    await checkAccessibility(page)
    await train.first().click()
    await expect(train).toHaveCount(1)
    await train.first().click()
    await expect(train).toHaveCount(0)
  })

  await test.step('the results page shows what it learned', async () => {
    await page.goto('/#results')
    await expect(page.getByRole('heading', { name: 'What it learned' })).toBeVisible({
      timeout: 40_000,
    })
    await checkAccessibility(page)
  })
})

test('the other pages open without errors', async ({ page }) => {
  const errors: string[] = []
  page.on('pageerror', (error) => errors.push(error.message))

  await page.goto('/#big')
  await page.getByRole('main').getByRole('button').first().click()
  await checkAccessibility(page)

  await page.goto('/#brain')
  await expect(page.locator('canvas')).toBeVisible()
  await checkAccessibility(page)
  await page.goto('/#answer')
  await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
  expect(errors).toEqual([])
})
