import { type ComponentType, lazy, Suspense, useEffect, useState } from 'react'
import Admin from './Admin.tsx'
import Answer from './Answer.tsx'
import BigQuestions from './BigQuestions.tsx'
import Results from './Results.tsx'
import type { Snapshot } from './types.ts'
import { usePolled } from './usePolled.ts'

// The 3D library is most of the site's weight, so it only loads on its own page.
const Brain = lazy(() => import('./Brain.tsx'))

export interface PageProps {
  snapshot: Snapshot | null
  error: string | null
}

const PAGES: Record<string, { name?: string; page: ComponentType<PageProps> }> = {
  answer: { name: 'Answer', page: Answer },
  results: { name: 'Results', page: Results },
  brain: { name: 'Brain', page: Brain },
  big: { name: 'Big questions', page: BigQuestions },
  admin: { page: Admin },
}

function currentPage(): string {
  const name = location.hash.slice(1)
  return name in PAGES ? name : 'answer'
}

export default function App() {
  const [current, setCurrent] = useState(currentPage)
  const { data: snapshot, error } = usePolled<Snapshot>('/snapshot.json')

  useEffect(() => {
    function follow() {
      setCurrent(currentPage())
      window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', follow)
    return () => window.removeEventListener('hashchange', follow)
  }, [])

  const Page = PAGES[current]!.page
  const isDemo = snapshot?.mode === 'demo'

  return (
    <div className={`site on-${current}`}>
      {isDemo && (
        <aside className="demo-note">
          <strong>This is a demo.</strong> The model is a stand-in. Answers are deleted daily and
          train nothing.
        </aside>
      )}
      <header>
        <a className="logo" href="#answer">
          <img src="icon.svg" alt="" width="28" height="28" />
          Human Gradient
        </a>
        <nav>
          {Object.entries(PAGES).map(
            ([key, { name }]) =>
              name && (
                <a key={key} href={`#${key}`} aria-current={current === key ? 'page' : undefined}>
                  {name}
                </a>
              ),
          )}
        </nav>
      </header>
      <main>
        <Suspense fallback={<p className="wide">Loading the 3D view…</p>}>
          <Page snapshot={snapshot} error={error} />
        </Suspense>
      </main>
      <footer>
        <p>
          {isDemo
            ? 'Demo answers are deleted every day.'
            : 'Your answer will be public and used to train a small AI model.'}{' '}
          I don't ask for names or emails. Your answers are kept with a random id that your browser
          makes up. A scrambled version of your network address is kept for 24 hours to slow down
          spam, then deleted. The database is in Canada, and the servers that process and back it up
          can be in other countries.
        </p>
        <p>
          Fact questions are from <a href="https://github.com/amazon-science/mintaka">Mintaka</a>{' '}
          (Sen et al., 2022, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>).
        </p>
      </footer>
    </div>
  )
}
