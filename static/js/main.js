"use strict";
/* ═══════════════════════════════════════════════════════════════════
   CineMatch — shared utilities
   Exports (via window): API, Toast, Card, Pagination, esc, fmt
   ═══════════════════════════════════════════════════════════════════ */

/* ── Escape HTML ────────────────────────────────────────────────────── */
function esc(s){
  return String(s)
    .replace(/&/g,"&amp;").replace(/</g,"&lt;")
    .replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}

/* ── Formatters ─────────────────────────────────────────────────────── */
const fmt = {
  money(n){
    if(!n) return "—";
    if(n>=1e9) return `$${(n/1e9).toFixed(2)}B`;
    if(n>=1e6) return `$${(n/1e6).toFixed(1)}M`;
    return `$${Number(n).toLocaleString()}`;
  },
  runtime(m){
    if(!m) return "—";
    const h=Math.floor(m/60), mm=m%60;
    return h ? `${h}h ${mm}m` : `${mm}m`;
  },
  rating(r){ return r ? Number(r).toFixed(1) : "—"; },
};

/* ── API client ─────────────────────────────────────────────────────── */
const API = {
  async _fetch(url, opts={}){
    let res;
    try{ res = await fetch(url, opts); }
    catch(e){ throw new Error("Network error — check your connection."); }
    if(!res.ok){
      let msg = `HTTP ${res.status}`;
      try{ const d=await res.json(); msg=d.error||msg; }catch(_){}
      throw new Error(msg);
    }
    return res.json();
  },
  get(url){ return this._fetch(url); },
  post(url,body){
    return this._fetch(url,{
      method:"POST",
      headers:{"Content-Type":"application/json"},
      body:JSON.stringify(body)
    });
  },
  postForm(url,fd){
    return this._fetch(url,{method:"POST",body:fd});
  },
};

/* ── Toast ───────────────────────────────────────────────────────────── */
const Toast = {
  _wrap: null,
  _get(){
    if(!this._wrap) this._wrap = document.getElementById("toastWrap");
    return this._wrap;
  },
  show(msg, type="info", ms=4500){
    const icon = {error:"fa-circle-exclamation",success:"fa-circle-check",
                  info:"fa-circle-info"}[type]??"fa-circle-info";
    const el=document.createElement("div");
    el.className=`toast toast-${type}`;
    el.innerHTML=`<i class="fa-solid ${icon}"></i><span>${esc(msg)}</span>`;
    this._get().appendChild(el);
    setTimeout(()=>{
      el.style.transition="opacity .3s";el.style.opacity="0";
      setTimeout(()=>el.remove(),320);
    },ms);
  },
  error(m){this.show(m,"error");},
  success(m){this.show(m,"success");},
};

/* ── Skeleton cards ──────────────────────────────────────────────────── */
function renderSkeletons(grid, n=12){
  grid.innerHTML = Array(n).fill(0).map(()=>`
    <div class="movie-card movie-card--skeleton">
      <div class="movie-card__img skel skel-card"></div>
      <div class="movie-card__foot">
        <div class="skel skel-text" style="width:72%"></div>
      </div>
    </div>`).join("");
}

/* ── Movie card ──────────────────────────────────────────────────────── */
function buildCard(movie, delay=0){
  const poster = movie.poster || "/static/img/no-poster.svg";
  const year   = movie.release_year || (movie.release_date||"").slice(0,4) || "";
  const rating = movie.vote_average ? fmt.rating(movie.vote_average) : "";

  const card = document.createElement("div");
  card.className = "movie-card fade-up";
  card.style.animationDelay = `${delay}s`;
  card.innerHTML = `
    <img class="movie-card__img" src="/static/img/no-poster.svg"
         data-src="${esc(poster)}" alt="${esc(movie.title)}" loading="lazy"
         onerror="this.src='/static/img/no-poster.svg'">
    <div class="movie-card__overlay">
      <div>
        <div class="movie-card__title">${esc(movie.title)}</div>
        <div class="movie-card__meta">
          ${rating?`<span class="movie-card__star"><i class="fa-solid fa-star"></i>${rating}</span>`:""}
          ${year?`<span>${year}</span>`:""}
        </div>
      </div>
    </div>
    <div class="movie-card__foot">
      <div class="movie-card__foot-title">${esc(movie.title)}</div>
    </div>`;

  card.addEventListener("click",()=>{ window.location.href=`/movie/${movie.movie_id}`; });

  // Lazy-load poster once card is in view
  const img = card.querySelector("img");
  if("IntersectionObserver" in window){
    const io = new IntersectionObserver(entries=>{
      if(entries[0].isIntersecting){ img.src=img.dataset.src; io.disconnect(); }
    },{rootMargin:"200px"});
    io.observe(img);
  } else {
    img.src = img.dataset.src;
  }

  return card;
}

/* ── Render movie grid ───────────────────────────────────────────────── */
function renderMovies(grid, movies, emptyMsg="No movies found."){
  grid.innerHTML = "";
  if(!movies || !movies.length){
    grid.innerHTML=`<div class="empty" style="grid-column:1/-1">
      <div class="empty__icon">🎬</div><div class="empty__text">${esc(emptyMsg)}</div></div>`;
    return;
  }
  movies.forEach((m,i)=> grid.appendChild(buildCard(m, i*0.04)));
}

/* ── Pagination ──────────────────────────────────────────────────────── */
function renderPagination(wrap, page, totalPages, onPage){
  wrap.innerHTML = "";
  if(totalPages<=1) return;

  function btn(label, target, isActive, disabled){
    const b=document.createElement("button");
    b.className="pg-btn"+(isActive?" active":"");
    b.disabled=disabled;
    b.innerHTML=label;
    b.addEventListener("click",()=>onPage(target));
    wrap.appendChild(b);
  }

  btn('<i class="fa-solid fa-chevron-left"></i>', page-1, false, page<=1);

  const delta=2;
  const pages=new Set([1,totalPages]);
  for(let p=page-delta;p<=page+delta;p++) if(p>=1&&p<=totalPages) pages.add(p);
  const sorted=[...pages].sort((a,b)=>a-b);

  let prev=null;
  for(const p of sorted){
    if(prev!==null && p-prev>1){
      const dots=document.createElement("span");
      dots.className="pg-dots";dots.textContent="…";wrap.appendChild(dots);
    }
    btn(p, p, p===page, false);
    prev=p;
  }

  btn('<i class="fa-solid fa-chevron-right"></i>', page+1, false, page>=totalPages);
}

/* ── Debounce ────────────────────────────────────────────────────────── */
function debounce(fn, ms){
  let t; return (...a)=>{ clearTimeout(t); t=setTimeout(()=>fn(...a),ms); };
}

/* ── Mobile nav ──────────────────────────────────────────────────────── */
(function(){
  const burger = document.getElementById("burger");
  const mobileNav = document.getElementById("mobileNav");
  if(!burger||!mobileNav) return;
  burger.addEventListener("click",()=> mobileNav.classList.toggle("open"));
  document.addEventListener("click", e=>{
    if(!burger.contains(e.target)&&!mobileNav.contains(e.target))
      mobileNav.classList.remove("open");
  });
})();

/* ── Expose ──────────────────────────────────────────────────────────── */
window.API=API; window.Toast=Toast; window.esc=esc; window.fmt=fmt;
window.buildCard=buildCard; window.renderMovies=renderMovies;
window.renderSkeletons=renderSkeletons; window.renderPagination=renderPagination;
window.debounce=debounce;
