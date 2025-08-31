const watchedWrappers = document.querySelectorAll('.movie-list-wrapper.watched');

watchedWrappers.forEach((wrapper) => {
    const movieList = wrapper.querySelector('.movie-list');
    const leftArrow = wrapper.querySelector('.arrow-left');
    const rightArrow = wrapper.querySelector('.arrow-right');
    const scrollAmount = 300;

    // Left arrow click → scroll left
    leftArrow.addEventListener('click', () => {
        movieList.scrollBy({ left: -scrollAmount, behavior: 'smooth' });
    });

    // Right arrow click → scroll right
    rightArrow.addEventListener('click', () => {
        movieList.scrollBy({ left: scrollAmount, behavior: 'smooth' });
    });
});


const ball = document.querySelector(".toggle-ball");
const items = document.querySelectorAll(
  ".container,.movie-list-title,.navbar-container,.sidebar,.left-menu-icon,.toggle"
);

ball.addEventListener("click", () => {
  items.forEach((item) => {
    item.classList.toggle("active");
  });
  ball.classList.toggle("active");
});

// HIDE NAVBAR ON SCROLL
let lastScrollTop = 0;
const navbar = document.querySelector('.navbar');

window.addEventListener('scroll', () => {
  let currentScroll = window.pageYOffset || document.documentElement.scrollTop;

  if (currentScroll > lastScrollTop) {
    // Scrolling down
    navbar.classList.add('hidden');
  } else {
    // Scrolling up
    navbar.classList.remove('hidden');
  }

  lastScrollTop = currentScroll <= 0 ? 0 : currentScroll;
});

// Convert genre text to bullet points
document.querySelectorAll(".movie-list-item-desc").forEach(desc => {
    // Get raw text and split by "|"
    const genres = desc.textContent.split("|").map(g => g.trim()).filter(Boolean);

    // Create a <ul> for the genres
    const ul = document.createElement("ul");
    ul.classList.add("movie-genres");

    genres.forEach(genre => {
        const li = document.createElement("li");
        li.textContent = genre;
        ul.appendChild(li);
    });

    // Clear original text and append the new bullet list
    desc.textContent = "";
    desc.appendChild(ul);
});
