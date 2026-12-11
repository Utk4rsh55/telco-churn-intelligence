/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        ivory: '#FAF8F3',
        sand: '#F1ECE1',
        borderWarm: '#E5DEC9',
        espresso: '#2E241D',
        slateWarm: '#6E6259',
        mocha: '#9C6644',
        sage: '#588157',
        amberWarm: '#D4A373',
        crimsonSoft: '#BC4749',
      },
      fontFamily: {
        serif: ['Newsreader', 'Georgia', 'serif'],
        sans: ['"Plus Jakarta Sans"', 'Inter', 'system-ui', 'sans-serif'],
      },
      boxShadow: {
        warm: '0 4px 20px -4px rgba(46, 36, 29, 0.06), 0 1px 4px -1px rgba(46, 36, 29, 0.04)',
      },
    },
  },
  plugins: [],
}
