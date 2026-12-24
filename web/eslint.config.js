import js from '@eslint/js'
import reactHooks from 'eslint-plugin-react-hooks'
import { defineConfig } from 'eslint/config'
import tseslint from 'typescript-eslint'

export default defineConfig(
  { ignores: ['dist', 'test-results', 'eslint.config.js'] },
  js.configs.recommended,
  tseslint.configs.recommendedTypeChecked,
  reactHooks.configs.flat.recommended,
  {
    rules: {
      // An async click handler is fine, they all catch their own errors.
      '@typescript-eslint/no-misused-promises': ['error', { checksVoidReturn: false }],
      // It can't see that setState only runs after the server has replied.
      'react-hooks/set-state-in-effect': 'off',
    },
  },
  { languageOptions: { parserOptions: { projectService: true } } },
)
