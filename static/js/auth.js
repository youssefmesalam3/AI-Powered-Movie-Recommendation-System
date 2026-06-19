"use strict";
/**
 * static/js/auth.js
 * Loads on every page (included in base.html).
 * Checks login state, updates nav, exposes window.Auth.
 */

const Auth = (() => {
  let _user = null;

  async function init() {
    try {
      const data = await API.get("/api/auth/me");
      _user = data.logged_in ? data : null;
    } catch (_) {
      _user = null;
    }
    _updateNav();
  }

  function _updateNav() {
    const loginBtn   = document.getElementById("navLoginBtn");
    const profileBtn = document.getElementById("navProfileBtn");
    const adminBtn   = document.getElementById("navAdminBtn");
    const userName   = document.getElementById("navUserName");
    const mobileProfile = document.getElementById("mobileProfile");
    const mobileLogin   = document.getElementById("mobileLogin");
    const mobileAdmin   = document.getElementById("mobileAdmin");

    if (_user) {
      loginBtn   && (loginBtn.style.display   = "none");
      profileBtn && (profileBtn.style.display = "");
      userName   && (userName.style.display   = "", userName.textContent = `Hi, ${_user.username}`);
      mobileProfile && (mobileProfile.style.display = "");
      mobileLogin   && (mobileLogin.style.display   = "none");
      if (_user.is_admin) {
        adminBtn    && (adminBtn.style.display    = "");
        mobileAdmin && (mobileAdmin.style.display = "");
      }
    } else {
      loginBtn   && (loginBtn.style.display   = "");
      profileBtn && (profileBtn.style.display = "none");
      userName   && (userName.style.display   = "none");
    }
  }

  function user()       { return _user; }
  function isLoggedIn() { return !!_user; }
  function isAdmin()    { return !!(_user && _user.is_admin); }

  async function logout() {
    try { await API.post("/api/auth/logout", {}); } catch (_) {}
    _user = null;
    window.location.href = "/";
  }

  // Run on every page load
  init();

  return { user, isLoggedIn, isAdmin, logout, refresh: init };
})();

window.Auth = Auth;
