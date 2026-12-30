/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        ink: "#08111f",
        panel: "#101d31",
        cyanline: "#5eead4",
      },
    },
  },
  plugins: [],
};
